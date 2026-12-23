"""Evidence-grounded Chinese slide text for the appended figure explanations."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Figures_1_4_explained_20261021'
BUILD=OUT/'_build'
E=json.loads((BUILD/'evidence.json').read_text(encoding='utf-8'))
A=E['assets'];P=[]
PUBLIC=ROOT/'outputs/breast_external_trajectory_comparison_20261021'
BREAST_REF='https://www.nature.com/articles/s41591-024-03011-9'
T_REF='https://www.nature.com/articles/s41467-018-06653-9'
CR_REF='https://cellrank.readthedocs.io/en/stable/notebooks/tutorials/kernels/400_cytotrace.html'

def page(title,sections,*,image=None,table=None,notes='',source='',subtitle='',image_height=780):
    P.append(dict(title=title,subtitle=subtitle,image=image,table=table,sections=[dict(heading=h,text=t) for h,t in sections],
                  notes=notes,source=source,image_height=image_height))

def table(headers,rows,widths=None):return dict(headers=headers,rows=rows,widths=widths)

P.append(dict(kind='full_figure',title='新版 Fig. 1：切片上的公开方法对照',image=E['new_figure1'],
              notes='A、B、C 保留原科学内容。D 是上皮队列的探索性公开方法切片投影，只对应 C(1) 的队列。D 纵轴与 C 对齐。PAGA/DPT 与 Palantir 共享 CellRank 起点。既有 PPT 页面全部保留。图中尚无匹配粒度的优越性检验。'))

page('Fig. 1：颜色、节点与阶段的读法',[
    ('点的颜色回答“表达了什么”','C 中的彩色点是真实细胞，继承所属 metacell 的 marker 程序。身份标签与功能状态并列显示，例如上皮身份和增殖可同时存在。单色只显示当前优势程序。'),
    ('线和符号回答“怎样连接”','黑线来自冻结图上抽取的路径，星号是精确 anchor，空心圆是选中的显示末端。线条交叉处不一定是分叉节点。附近细胞也不一定属于这条图路径。'),
    ('阶段根据图与伪时序判读','箭头按 constrained pseudotime 增加方向标注。并列值用 root-to-tip 展示顺序。后续“近根、中段、末段”是沿图路径的位置，不是实际采样时间。'),
    ('生物学解释的表达方式','先给出 marker 支持的状态，再说明路径如何连接这些状态。只有身份鉴定与方向证据都足够时，才进一步讨论细胞类型转换。当前主要解释状态分支与功能程序。')
],source='冻结 Fig. 1C 的绘图规则、节点程序分数及空间走廊细胞表',notes='Fig1C root 内按基因中位数与 IQR+.1 稳健标准化，分数截断[-3,3]后求程序均值。最高分>.25且领先第二名>.15才标色，其余 Unresolved。至少2个实测marker。D使用完整上皮队列参考和原始细胞直接评分，与C的注释单位不同，不能直接比较颜色占比。')

page('R0／C13：上皮状态与增殖相关分支',[
    ('图中的位置和颜色','左侧竖向及左下弯曲区域有较多橙色增殖点，并穿插紫色腔面相关点。右侧区域较多青绿色 basal-like 点，与洋红色 CLDN4/CEACAM6-rich 点混合。星号位于左侧中部。'),
    ('每种颜色的依据','紫色：FOXA1/GATA3/MLPH/AGR3。橙色：MKI67/TOP2A/CENPF。洋红：CLDN4/CEACAM6/KLF5。青绿：KRT5/KRT14/KRT15。灰色：当前规则无法明确区分。'),
    ('这条轨迹主要表达什么','精确 anchor MC0358 为 basal-like 程序。一条分支后段集中出现增殖程序，另外两条保留较多基底样或混合上皮特征。可概括为上皮相关状态的分支化组织，包含增殖相关延伸。')
],image=A['Fig1C_C13'],source='原 Fig. 1C(1) 及其冻结节点程序分数',notes=f'FOXA1/GATA3及KRT14与乳腺上皮身份相关，但Basal-like只是当前marker标签，不直接等于basal-like乳腺癌分型。来源：{BREAST_REF}。走廊15111细胞，cycling21.75%，basal-like14.69%，luminal6.95%，CLDN4/CEACAM6-rich7.06%，unresolved49.55%。这些是筛选背景比例，不是全切片或全root组成。图例颜色不是全局聚类颜色。',image_height=830)

short={'Unresolved':'未明确','Basal-like identity':'基底样','Luminal identity':'腔面相关','Cycling program':'增殖','CLDN4/CEACAM6-rich':'CLDN4/CEACAM6-rich','IL7R/CCR7-rich T-like':'IL7R/CCR7-rich','CCL5/GZMA-rich':'CCL5/GZMA-rich','CD8/NKG7-rich':'CD8/NKG7-rich','Checkpoint-associated':'检查点相关'}
def phase_table(root):
    rows=[]
    for i,r in enumerate(E['fig1_roots'][root]['routes'],1):
        pieces=[]
        for s in r['thirds']:
            top=list(s['counts'].items())[:2]
            pieces.append('、'.join(f'{short[k]}{v}' for k,v in top))
        rows.append([f'L{i}\n末端 {r["tip_node"]}',*pieces,f'{short[r["tip_program"]]}\nτ={r["tip_tau"]:.3f}'])
    return table(['路径','近根区段','路径中段','路径末段','末端程序'],rows,[210,310,310,310,300])

page('R0：沿三条路径具体看见了什么',[
    ('L2 是最清楚的增殖相关延伸','通向节点3548的路径共37个节点。近根段以未明确或基底样状态为主，中段出现腔面相关节点，最后三分之一的12个节点全部标为增殖程序。'),
    ('L1、L3 保留上皮状态异质性','通向5241的路径经过基底样、腔面相关与CLDN4/CEACAM6-rich状态，末端仍为基底样。通向2535的路径较长区段保持基底样特征。'),
    ('可采用的过程名称','上皮状态异质性及增殖相关分支。现有结果支持多个上皮相关程序相互连接，不能命名为“基底细胞依次分化成腔面细胞和肿瘤细胞”。')
],table=phase_table('C13'),source='冻结根至末端路径及 root 内 marker 评分',notes='表内数字为对应路径三等分区段中的节点数，列出占比最多的两类，未列类别仍保留在源数据。三等分依据路径节点次序，不是伪时序等宽分箱。5241、3548、2535的空间位置分别大致对应图右侧下方、左上方及右侧中上方。root的分数 basal .61，其余分别约-.12,-.33,-.34。未明确节点较多，不能补成无证据的中间细胞类型。')

page('R1／C00：T-like 背景中的功能状态分支',[
    ('图中的位置和颜色','左上密集区域以蓝色 IL7R/CCR7-rich T-like 背景为主，紫色检查点相关点与粉色增殖点穿插。向右、向下延伸的区域细胞更分散，局部混合多种程序。'),
    ('marker 分别说明什么','蓝：IL7R/CCR7/LTB。橙：CCL5/GZMA/CD69，提示效应或活化相关特征。青绿：CD8A/NKG7/PRF1，提示细胞毒相关特征。紫：TIGIT/LAG3/HAVCR2/PDCD1。粉：增殖。'),
    ('root 与过程的实际依据','精确 anchor MC0572 在原评分中为 Unresolved，不能把它直接叫作初始T细胞。一条展示路径末段富集增殖标签，其他路径混合细胞毒等程序。可解释为T-like背景中的功能状态分支。')
],image=A['Fig1C_C00'],image_height=770,source='原 Fig. 1C(2) 及冻结评分',notes=f'走廊7803细胞。IL7R/CCR7-rich33.18%，CCL5/GZMA-rich3.83%，CD8/NKG7-rich1.33%，checkpoint7.60%，cycling6.87%，unresolved47.19%。checkpoint-associated不能等同终末耗竭。乳腺TIL即使表达PD-1仍可能保留多功能性：{T_REF}。细胞毒与检查点不是互斥细胞身份。')

page('R1：有增殖相关末段，未形成完整发育链',[
    ('L1 的后段偏增殖','通向节点5220的路径中，最后三分之一包含6个增殖节点，也有未明确、IL7R/CCR7-rich和CCL5/GZMA-rich节点。末端5220为增殖状态。'),
    ('L2、L3 的末端身份尚不明确','通向4295和2072的末端均为Unresolved。沿途可见增殖、CD8/NKG7-rich及检查点相关状态，不能仅根据线条给它们命名为不同终末谱系。'),
    ('方向证据如何读','末端2072的 constrained pseudotime 为0。空心圆只表示显示路径末端，不能一概当成晚期命运。当前不支持直接写成 naïve T、effector T、exhausted T 的完整顺序。')
],table=phase_table('C00'),source='冻结 R1 路径、节点评分与 constrained pseudotime',notes='所有三条路径的anchor为同一节点572。最初程序分数IL7R/CCR7约.22，未达.25阈值，其他分数也未满足优势判定。黑箭头中部分是伪时序并列时的展示顺序，不能把全部箭头视为同等强度的推断方向。')

page('R2／C21：T-like 状态与效应相关程序的连接',[
    ('图中的位置和颜色','右下星号附近有较密集的绿色 IL7R/CCR7-rich 背景。黑线向中部和左上等区域延伸，沿途混合金色、蓝色、紫色与珊瑚红色细胞。'),
    ('本图的颜色与 R1 不同','绿：IL7R/CCR7-rich。金：CCL5/GZMA-rich。蓝：CD8/NKG7-rich。紫：检查点相关。珊瑚红：增殖。marker 集与R1相同，颜色配置不同，应按本图图例读取。'),
    ('对应的过程解释','精确 anchor MC2020 为Unresolved，附近细胞的绿色不能代替anchor身份。部分近根路径有IL7R/CCR7-rich节点，较后区段出现CCL5/GZMA-rich与CD8/NKG7-rich，提示T-like状态与效应相关程序的联系。')
],image=A['Fig1C_C21'],image_height=900,source='原 Fig. 1C(3) 及冻结节点程序分数',notes='走廊7847细胞。IL7R/CCR7-rich33.91%，CCL5/GZMA-rich3.96%，CD8/NKG7-rich1.58%，checkpoint7.62%，cycling4.88%，unresolved48.04%。R1和R2的相同程序不应被解释成已证实的不同细胞谱系。图中tip4678左上/中上，4186更靠左上，2072位于中部偏右。')

page('R2：两条路径连接到 CCL5/GZMA-rich 末端',[
    ('L1 的后段出现效应与细胞毒特征','通向4678的路径近根三分之一有6个IL7R/CCR7-rich节点。末段包含4个CD8/NKG7-rich、2个CCL5/GZMA-rich及2个检查点相关节点，末端为CCL5/GZMA-rich。'),
    ('L3 保留较多 IL7R/CCR7-rich 状态','通向4186的路径前中段都有较多IL7R/CCR7-rich节点，末段仍有这类状态，并出现检查点、增殖等标签，末端同样为CCL5/GZMA-rich。'),
    ('这两条路线并非简单重复','它们通过不同的中间状态连接到相近的末端程序。L2末端2072未明确分类且τ=0。较稳妥的结论是root条件下的多条免疫状态路径，部分与效应程序相联系。')
],table=phase_table('C21'),source='冻结 R2 路径、节点程序分数与伪时序',notes='“效应”是程序解释，不是证明每个节点属于纯T细胞群。根附近全零或并列伪时序较多，不适合硬划分成三个成熟阶段。路径三等分仅用于定位和归纳。')

for method,title,sections,notes in [
('CellRank','CellRank：基底样状态之间的表达排序',[
('起点和显示末端','原生GPCCA初始状态代表细胞为145491，映射至metacell2389。当前统一评分将起点和显示末端均标为basal-like。提取路径的5个节点中4个为basal-like，1个未明确。'),
('它提出的生物学联系','结果主要连接不同组织位置的基底样相关状态。相同大类标签内部仍可有表达强度或功能差异，当前少量标签尚不能把这些差异命名为不同细胞类型。'),
('黑线代表哪些输出','上皮队列识别3个宏状态，按阈值调用1个终态。图中黑线是转移矩阵上到终态的负对数概率最优路径，不是CellRank全部动力学，也不是物理移动路线。')
],f'原始上皮队列54348细胞，固定抽1800个，313靶向基因。一个初态是native默认设置，非自动确定root数量。终态stability>=.96。CellRank无spliced/unspliced可用，使用CytoTRACEKernel。检测基因数与ct_pseudotime rho=-.928，raw library size rho=-.797，与其构造相关但不能单凭相关宣布算法错误。来源：{CR_REF}'),
('PAGA+DPT','PAGA＋DPT：基底样相关状态连接到增殖',[
('起点与两条显示路线','起点沿用CellRank，未使用我们的anchor。PAGA聚类树产生两条展示路径，一条末端为Cycling program，另一条末端为Unresolved。'),
('较清楚的一条程序联系','通向增殖末端的路径先经过基底样相关状态，后段出现MKI67/TOP2A/CENPF程序。它与NicheForest R0的增殖相关延伸具有一致性。'),
('怎样理解另一条路线','另一末端缺乏优势标签，不能为了完整叙事而补命名。PAGA结构用相邻聚类内的表达kNN路径投影到切片，因此部分相邻表达状态在组织中相距较远。')
],'PAGA/DPT不独立找根。共享CellRank初态。显示路线由原生聚类最大生成树加表达kNN实现，不是原生空间轨迹方法。部分路线的DPT并非全程单调，箭头按各段伪时序而非一律按root-to-tip方向。不能把长连线当作生物学错误的直接证据。'),
('Palantir','Palantir：基底样相关状态与增殖程序',[
('起点、伪时序和终态','起点沿用CellRank。Palantir自行计算扩散空间、伪时序、终态和命运概率，本次调用出1个终态。显示末端被统一marker规则标为增殖程序。'),
('路径上的程序变化','提取路径的前3个节点为basal-like，后3个为cycling。可解释为基底样相关上皮状态与增殖状态之间的联系。增殖是一种可叠加于细胞身份的功能状态。'),
('与我们的结果怎样对照','它支持R0增殖相关联系的存在。我们的图保留了更多局部走向和分支，但当前输入量与分析粒度未匹配，不能仅按路径分支数量判定准确性。')
],'Palantir使用1800原始细胞并共享CellRank起点，不是第二次独立起源发现。黑线是表达kNN到原生终态的路径适配器，命运概率本身保存在原生输出中。此图不能概括Palantir所有不确定性与可能路径。')
]:
    page(title,sections,image=str(PUBLIC/'epithelial'/f'{method.replace("+","_")}_spatial.png'),image_height=900,
         source='固定抽样 breast 上皮队列的原生公开方法输出与统一marker注释',notes=notes)

page('Fig. 1C 与 D：相同程序联系，不同空间组织',[
    ('上皮结果中的一致性','NicheForest R0、PAGA＋DPT和Palantir均显示上皮相关状态与增殖程序的联系。CellRank的展示路径主要连接基底样相关状态。不能将公开方法概括为完全没有生物学解释。'),
    ('NicheForest 展示出的特点','冻结路径保留多个root条件下的局部转折和分支，并可与各自附近的细胞状态结合解读。当前图支持组织过程可读性与空间组织差异的展示。'),
    ('正式优越性结论的证据位置','Fig.3模拟真值承担分支恢复准确性的证据。此处D为探索性真实组织投影。后续统一输入、分析粒度、重复次数和独立注释后，才能评估真实数据上的生物学一致性差异。')
],image=A['Fig1D_comparison'],image_height=560,source='新版 Fig. 1D 及六组公开流程推断结果',notes='D只展示上皮队列，比较对象是C(1)而非C三个root逐列配对。三个公开流程共享CellRank起点。C仍使用原root内metacell注释，D为队列级原始细胞注释。方法带空间约束导致更局部不是独立生物学正确性的证明。湿实验不一概必要，但因果或实际细胞类型转换需要更直接证据。')

page('Fig. 4：从冻结分支到功能证据',[
    ('输入对象','这份功能分析使用另一版冻结branch-scale T0，覆盖883个唯一metacell，包含3个root与7条分支。先固定树、分支和步骤，再做功能评分，避免按照漂亮的富集结果重画结构。'),
    ('43 个主要程序怎样得到','11个预定义免疫或状态signature，加上32个可用Hallmark集合。去除分支构建所选HVG并集，每个集合至少保留3个实测基因。对log表达标准化后求集合平均分，再做分支对比与趋势检验。这里没有计算GSEA的NES。'),
    ('不同面板回答不同问题','A展示root、分支、步骤的层级。B检验分支相对功能差异。C将功能空间与伪时序对照。D把步骤放回切片。E总结分支共享和特异的GO/Reactome功能联系。'),
    ('“独立”在这里的具体含义','主要分数排除了分支构建的高变基因，但仍来自同一表达面板。它是避免直接复用特征的内部验证设计，不能称为外部实验验证，也不意味着43个分数统计上互不相关。')
],source='冻结P8功能分析脚本、基因集可用性及程序索引',notes='主要family external_curated和Hallmark_2020。z-score在覆盖的metacell中计算。MIN_GENES3。GO/Reactome为次级描述证据。建树原始PCA也使用该表达面板，因此leave-HVG-out不等于完全独立数据。')

page('Fig. 4A：root、分支和有序步骤的层级',[
    ('环形图画了什么','内层表示R0/R1/R2，中层表示7条分支，外层表示分支内部冻结的步骤。外围标签给出代表性统计程序。中心883是唯一支持metacell数，分支间共享节点使分支数目不能直接相加。'),
    ('颜色与宽度怎样得到','root与branch保持红、蓝、绿系列。步骤填色来自所选优势程序的功能类别。步骤扇区宽度按√n缩放，小样本步骤用浅色提示，因此扇区角度不能直接读取细胞百分比。'),
    ('可以从中得出什么','同一root内部存在功能不同的分支，同一分支又包含有序的程序变化。旁边的匹配单树比较显示程序分离度与纯度较高，完整数值在后续C(4)解读页列出。')
],image=A['Fig4_A'],image_height=900,source='Fig. 4A 原始面板、程序架构及步骤分配',notes='R0两分支、R1三分支、R2两分支。程序标签按统计证据选择，有些来自负效应，不能都称为激活。R1b0缺氧为负，R2b0补体为负。matched-control continuity不改善，统一在定量对照页说明，不在每条结构解释后反复插入。')

page('Fig. 4B：热图比较分支相对程序',[
    ('行、列和红蓝的意思','43行是主要功能程序，7列是分支。红色表示该分支相对同root其他分支得分更高，蓝色表示更低。颜色是标准化效应量，不是原始基因表达量，也不是伪时序。'),
    ('效应量与统计检验','以程序分数的组间均值差除以合并标准差，再做小样本校正，得到Hedges g。空间块内置换标签499次，BH校正。主要筛选门槛为|g|≥0.5、q≤0.10。'),
    ('图中的附加标记','空心标记对应满足预设筛选规则的分支—程序组合，右侧计数概括一个程序在多少分支达到阈值。层次聚类用于整理具有相似分支效应的程序，不重新定义树的连接。')
],image=A['Fig4_B'],image_height=740,source='Fig. 4B 原始热图、分支signature对比表及P8统计脚本',notes='比较在root内部进行，因此两分支root的效应正负会对称，不能把跨root同一色值当同一个绝对表达水平。q校正的检验集合与raw p不同，不把q写成bootstrap置信度。Fig4B本质是基因集打分对比，不是默认采用GSEA NES或ORA超几何检验。')

branch_rows=[['R0-b0','B-cell signature','+1.158','16'],['R0-b1','B-cell signature','−1.158','15'],
             ['R1-b0','Hypoxia','−1.319','33'],['R1-b1','UV Response Dn','+1.107','25'],
             ['R1-b2','G2/M checkpoint','+1.386','17'],['R2-b0','Complement','−3.021','43'],['R2-b1','Complement','+3.021','43']]
page('Fig. 4B：七条分支的实际结果与方向',[
    ('R0 与 R2 是相对对比','R0-b0的B-cell signature高于同root比较分支，R0-b1较低。R2-b1的补体程序高于R2-b0。两分支对比的正负对称不是两次独立发现。'),
    ('R1 的分支功能不同','R1-b0的Hypoxia为相对较低。R1-b2的G2/M较高，支持细胞周期相关状态差异。R1-b1的UV Response Dn集合得分较高，这个集合名称不表示样本接受了紫外照射。'),
    ('signature 不能直接当细胞类型','B-cell signature来自CD19/CD79A/MS4A1等集合。源注释中R0-b0的B细胞比例仅约0.34%，它还是混合群体，不能据此命名为“向B细胞分化”。')
],table=table(['分支','最显著程序标签','Hedges g','达标程序数'],branch_rows,[240,650,230,320]),
source='7条分支的原始身份审计与细胞组成表',notes='各最显著程序的best q约.00358。达标程序数来自主要43程序，包含正负效应。R0b0源粗注释Tcell33.85%，Tumor_Epithelial21.99%，Bcell.34%。混合组成与少量实测基因决定signature解释需谨慎，不把它写成B细胞丰度。对低氧集合定义的参考：https://www.gsea-msigdb.org/gsea/msigdb/human/geneset/HALLMARK_HYPOXIA.html')

page('Fig. 4C(1)：功能程序空间中的分支身份',[
    ('点、颜色与骨架','每个点对应一个纳入功能分析的metacell，颜色表示7条冻结分支。星号为该版本root，白心节点为分支内状态中心，连线连接按状态中位伪时序排序的中心。'),
    ('坐标怎样构建','先用43个程序分数标准化并计算二维t-SNE，保留功能相似性的角度信息。再将伪时序与原始二维半径共同映射为圆盘半径，得到Poincaré-style展示。'),
    ('本图表达的结果','部分分支在功能空间占据不同区域，同时存在相邻或混合区域。它帮助观察功能组织与分支结构的对应关系，不能把所有圆盘距离视为严格的生物学距离。')
],image=A['Fig4_C1'],image_height=1050,source='Fig. 4C(1) 原图与程序空间构建脚本',notes='t-SNE perplexity35，random_state17，max_iter1400，旋转28度。半径r=.075+.875*(.70*sqrt(tau)+.30*sqrt(rank_bio_radius))，clip[.055,.955]。它不是在双曲空间训练出的模型，不是Poincaré距离证据。角度和半径为辅助展示，不改冻结树。')

page('Fig. 4C(2)：伪时序在同一功能地图上的位置',[
    ('颜色变为早晚顺序','坐标与C(1)完全相同，颜色改为root-conditioned pseudotime，紫色偏早、黄绿色偏晚。背景不再按分支配色，便于观察不同root下的相对排序。'),
    ('可以读到什么','可对照相同骨架，观察状态中心与早晚细胞分布，以及不同分支是否经过不同功能区域。各root伪时序是内部归一化位置，不能直接比较真实发育速度。'),
    ('中心早、外围晚的来源','圆盘半径已显式使用伪时序，因此中心偏早和外围偏晚部分由展示设计决定，不能把这一径向梯度再当作伪时序正确性的独立证明。')
],image=A['Fig4_C2'],image_height=1050,source='Fig. 4C(2) 原图与坐标公式',notes='不把同一功能程序地图中早晚点的空间分离当第二次独立的排序验证。独立排序支持需要与程序分数相关、外部时间或实验依据比较。白心状态节点尺寸受状态样本量影响。')

page('Fig. 4C(3)：各区域由什么功能程序主导',[
    ('颜色对应七个功能模块','蓝：淋巴身份。绿：髓系/APC。红：细胞周期与增殖。橙：炎症信号。紫：应激与代谢。黄：生长与合成。青：重塑与血管相关。这里颜色与C(1)分支色不同。'),
    ('优势模块怎样得到','将43个程序归入预设模块，各模块计算标准化分数的平均值，再选每个metacell得分最高的模块。单色显示优势功能，其他功能仍可能同时存在。'),
    ('图中观察到的功能组织','图左下较多淋巴身份区域，上方有髓系/APC与炎症相关状态，右下可见生长合成和细胞周期相关区域。分支穿过不同程序区域，提供解释结构的功能背景。')
],image=A['Fig4_C3'],image_height=1050,source='Fig. 4C(3) 原图与预设模块字典',notes='模块不是独立聚类得到的细胞类型。根据代码，模块集合允许不同基因集存在相关性。不能将R0在红色区域解释成某细胞一定分化成红色细胞。这里的红色代表功能。')

effects=[['程序分离度','+0.057','[+0.027, +0.099]'],['程序纯度','+0.154','[+0.092, +0.188]'],['功能连续性','−0.063','[−0.086, −0.012]']]
page('Fig. 4C(4)：复杂度匹配的全局树对照',[
    ('控制哪些因素','在同一批功能地图点上叠加单一全局树，并使用复杂度匹配的分组做定量比较，尽量避免仅因多树分组更多就获得优势。图上的线密集本身不作为性能指标。'),
    ('定量结果支持的优势','多树相对匹配全局树的程序分离度和程序纯度更高，配对区间均位于零上方。它支持多root组织能更好地区分不同功能状态。'),
    ('结论的适用范围','功能连续性没有同步改善。分离度原始值为−0.010与−0.067，属于相对改善，不等于形成了高度分离的功能簇。当前优势应落在功能区分与纯度。')
],image=A['Fig4_C4'],image_height=800,table=table(['多树减匹配全局树','点估计差值','配对95%区间'],effects,[590,270,580]),
source='同批883个metacell的P9匹配对照与bootstrap源表',notes='program_separation valid bootstrap494次，purity/continuity499次。多树separation-.0100416对照-.0670377。purity .2066378对照.0526423。continuity .0269531对照.0901674。图形与统计共同解释，统计来自程序空间，不来自人工圈选的漂亮区域。')

step_text={
'R0_b0':[
('S0 与 S1：细胞周期相关','S0为G2/M checkpoint，S1为Proliferation，分别有13和22个metacell。表示早段两个有序区段具有不同的周期/增殖程序突出程度，不能把二者当作两个独立细胞类型。'),
('S2 与 S3：后段功能背景改变','S2选择Naive/memory T相关程序，S3选择Xenobiotic Metabolism，各22个metacell。提示后段优势表达程序由增殖相关转向免疫状态和代谢相关背景。'),
('过程的命名','可称为增殖相关、免疫状态及代谢程序的有序切换。该分支的细胞组成混合，不能称为“增殖细胞发育成初始T细胞”。')],
'R1_b1':[
('S0：Adipogenesis 相关表达背景','S0为184个metacell的trunk，中位τ约.103。该Hallmark集合高分表示相关基因程序较突出，不等于该步骤由脂肪细胞组成。'),
('S1 至 S3：重塑、代谢与信号程序','S1 Myogenesis为26个metacell，S2 Xenobiotic Metabolism为25个，S3 IL-6/JAK/STAT3为25个。与组织重塑、外源物处理及炎症信号相关程序相联系。'),
('过程的命名','可称为重塑及代谢相关背景向炎症信号相关状态的有序程序变化。Myogenesis标签不能直接写成细胞变成肌细胞。')],
'R1_b2':[
('早段：E2F 与生长响应背景','S0 E2F targets为111个metacell，S1 Estrogen response late为24个。前者与细胞周期相关，后者为雌激素响应基因集合，不代表实验施加了雌激素。'),
('后段：代谢与组织环境相关程序','S2 Glycolysis和S3 Coagulation各24个metacell，提示较后区段的糖酵解及凝血相关表达特征。Coagulation高分不等于在切片中直接观察到血栓。'),
('过程的命名','可称为周期/生长响应、代谢和凝血相关程序的有序变化，作为该分支功能异质性的解释。不能只凭程序名确定具体细胞身份转换。')],
'R2_b1':[
('S0 至 S1：响应与重塑相关程序','S0 Androgen Response仅3个metacell，S1 Myogenesis为8个。起始小样本步骤需要谨慎，不应概括为激素驱动的细胞分化。'),
('S2 至 S3：免疫相关程序','S2 Myeloid-like为8个，S3 IL-2/STAT5为7个。代表基因集选择显示髓系样表达与免疫信号相关状态；不能写成肌细胞转分化为髓系细胞。'),
('过程的命名','可称为重塑相关背景与免疫调节程序之间的有序联系。该分支与R2-b0的补体差异提供额外功能对比，但空间步骤本身仍是状态层面证据。')]
}
for key,asset in [('R0_b0','Fig4_D1'),('R1_b1','Fig4_D2'),('R1_b2','Fig4_D3'),('R2_b1','Fig4_D4')]:
    ss=[r for r in E['fig4_steps'] if r['branch_id']==key]
    color_names={'Immune identity':'蓝色','Cell cycle':'红色','Immune signaling':'紫色','Stress / damage':'棕色',
                 'Metabolic':'绿色','Growth / hormone':'橄榄色','Tissue remodeling':'紫红色','Other':'灰色'}
    rows=[[f'S{r["step_order"]}',r['primary_program']+'（'+color_names.get(r['primary_module'],'灰色')+'）',str(r['n']),f'{r["median_tau"]:.3f}'] for r in ss]
    page(f'Fig. 4D：{key.replace("_","-")} 的空间步骤',step_text[key],image=A[asset],image_height=650,
         table=table(['步骤','图中选择的代表程序','metacell数','中位τ'],rows,[160,850,220,210]),
         source='Fig. 4D对应原图、冻结步骤与源绘图程序的代表标签选择',
         notes='灰色为全5405个metacell的切片背景。彩色点为该冻结步骤的metacell，色调来自主要程序类别，深浅按该步骤程序分数的10%–90%分位范围映射。等高线是空间点密度，不是细胞运动路线。不同线型区分步骤。每步标签从满足分支特异性或连续趋势规则、且该步均分>0的程序中，结合step-z与证据强度选择，因此是代表标签而非唯一活跃通路。\n步骤源证据：'+json.dumps(ss,ensure_ascii=False))

page('Fig. 4E：分支共享与特异的功能联系',[
    ('外圈和连带分别表示什么','左侧为7条分支，右侧为功能模块。连带把分支与相关GO/Reactome模块相连，表示统计关联。它既不表示两类细胞发生通讯，也不表示分支相互促进或抑制。'),
    ('连带宽度怎样计算','次级分析检验程序分数与伪时序的Spearman相关，筛选家族内BH q≤.05的条目。按模块挑选最强条目，以|相关系数|×[−log10(q)]为权重，每分支保留前4模块并归一化。'),
    ('具体有哪些结果','R0-b0包括细胞周期、免疫调节、炎症与转运模块。R1多条分支共享骨架重塑和转运相关模块。R2-b1连接免疫调节、炎症及骨架相关模块，提示共享功能背景中仍有分支差别。'),
    ('正负方向需要回到源表','连带权重取绝对值，因此正相关与负相关都可以形成较粗连带。例如R0-b0的有丝分裂条目随伪时序负相关，不能解释成该条目沿程增强。')
],image=A['Fig4_E'],image_height=950,source='Fig. 4E原图、次级连续伪时序检验与原始连带构建函数',
notes='R0b0 Reactome Cell Cycle Mitotic rho=-.3032 q=.02984，炎症负调控GO:0050728 rho+.38075 q=.00770。R1b1 supramolecular fiber organization rho+.35649 q1.06e-6。R1b2 vesicle-mediated transport rho+.31480 q.000586。R2b1 immunoregulatory interactions rho+.52889 q.02564。图中剔除viral/hiv/kidney/renal等名称作为展示过滤，但不删除原统计结果。Secondary模块按关键词归并，不是直接实验测到的独立模块。原始link证据已保留在审计数据。')

page('Fig. 1 与 Fig. 4：编号对应与结论层级',[
    ('同名 R0/R1/R2 不代表同一个 anchor','Fig.1使用MC0358、MC0572、MC2020。Fig.4源数据使用MC1011、MC0241、MC2015。当前是不同冻结对象，不能直接把Fig.1的上皮R0与Fig.4的B-cell signature拼成上皮变B细胞的过程。'),
    ('两张图目前各自支持什么','Fig.1支持最新轨迹在组织中的位置、分支走向及局部marker联系。Fig.4支持其冻结分支的功能差异、有序程序和空间步骤分布。两者应分别解释，正式串联前需要节点与branch映射。'),
    ('可以保留的模型叙事','多root组织允许并行状态路径及共享状态。模拟数据提供分支恢复证据。真实组织中可结合局部marker和功能程序解释不同分支，而不用把所有路径写成已证实的谱系转换。'),
    ('这些解释页怎样使用','现有数据可以支持“状态联系、程序差异、组织定位”等表述。确定细胞类型转换方向或跨树因果作用，需要更直接证据。该边界集中在此说明，不削弱前面有数据支持的具体结果。')
],table=table(['对象','R0 anchor','R1 anchor','R2 anchor'],[
 ['Fig.1 最新空间轨迹','MC0358','MC0572','MC2020'],['Fig.4 冻结功能分析','MC1011','MC0241','MC2015']],[570,290,290,290]),
source='两版冻结节点表的精确root记录',notes='这是可直接由is_root与display_hub字段核对的版本差异，不只是标签不同。源树编号不同，在统一映射之前不进行跨图逐root功能归因。本页供作者内部理解和整理论文证据，不作为新增生物学发现。')

ledger={'NicheForest':'本文方法','root':'起始条件或精确anchor','metacell':'合并细胞的分析单元','marker program':'基于预设marker集合的表达程序','Unresolved':'当前规则未明确分类','CellRank':'CytoTRACEKernel与GPCCA流程','PAGA＋DPT':'共享CellRank起点的图抽象与伪时序','Palantir':'共享CellRank起点的命运推断','Hedges g':'小样本校正标准化均值差','BH q':'多重检验校正后的q值','Poincaré-style':'伪时序锚定的圆盘展示，不表示双曲模型训练'}
payload={'slides':P,'terminology':ledger,'figure1_root_evidence':E['fig1_roots'],
         'fig4_root_anchors':E['fig4_root_anchors'],'source_deck_slide_count':8}
(BUILD/'explanation_content.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding='utf-8')
print('Prepared',len(P),'new slides; original 8 slides will remain')
