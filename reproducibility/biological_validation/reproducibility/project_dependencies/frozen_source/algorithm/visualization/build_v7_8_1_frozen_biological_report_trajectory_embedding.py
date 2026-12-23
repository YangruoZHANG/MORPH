#!/usr/bin/env python
from __future__ import annotations

import csv
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.text.paragraph import Paragraph
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "outputs" / "reports_v7_8_1_FROZEN"
SOURCE = (
    ROOT
    / "outputs"
    / "reports"
    / "all7_biological_report"
    / "完整轨迹生物学过程解释.docx"
)
OUTPUT = (
    REPORT_DIR / "完整轨迹生物学过程解释_v7_8_1_冻结版.docx"
)
EVIDENCE = (
    REPORT_DIR
    / "trajectory_evidence_v781_frozen_A0"
    / "TRAJECTORY_EVIDENCE_SUMMARY.csv"
)
FIGURE_ROOT = (
    ROOT
    / "outputs"
    / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
    / "06_final_exact_anchor_direction_v3"
)
RELATION_FIGURE_ROOT = (
    ROOT
    / "outputs"
    / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
    / "04_tree_tree_interaction_v12"
)
RELATION_TABLE = (
    ROOT
    / "outputs"
    / "v7_8_1_exact_mapping_generic_relation_layer_FROZEN"
    / "FINAL_SUPPORTED_RELATION_EDGES.csv"
)
RELATION_BIOLOGY_TABLE = (
    ROOT
    / "outputs"
    / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
    / "04_tree_tree_interaction_v12"
    / "ALL7_FROZEN_RELATION_BIOLOGICAL_INTERPRETATION.csv"
)
EMBEDDED_FIGURE_ROOT = (
    ROOT / "tmp" / "report_v781_trajectory_embedding" / "embedded_figures"
)


def load_evidence() -> dict[tuple[str, str, int], dict[str, str]]:
    with EVIDENCE.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (row["dataset"], row["root_cluster"], int(row["component_id"])): row
        for row in rows
    }


def set_cell_text(cell, text: str) -> None:
    cell.text = text
    for paragraph in cell.paragraphs:
        paragraph.paragraph_format.space_after = 0


def keep_table_row_together(row, repeat_as_header: bool = False) -> None:
    properties = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    cant_split.set(qn("w:val"), "true")
    properties.append(cant_split)
    if repeat_as_header:
        header = OxmlElement("w:tblHeader")
        header.set(qn("w:val"), "true")
        properties.append(header)


def replace_picture(paragraph, image_path: Path, width_inches: float) -> None:
    for child in list(paragraph._p):
        if child.tag.endswith("}r") or child.tag.endswith("}hyperlink"):
            paragraph._p.remove(child)
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=Inches(width_inches))
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER


def replace_text_everywhere(doc: Document, replacements: list[tuple[str, str]]) -> None:
    paragraphs = list(doc.paragraphs)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                paragraphs.extend(cell.paragraphs)
    for paragraph in paragraphs:
        for run in paragraph.runs:
            if run._r.xpath(".//w:drawing | .//w:pict"):
                continue
            text = run.text
            for old, new in replacements:
                text = text.replace(old, new)
            run.text = text


def insert_paragraph_after(paragraph, text: str) -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_paragraph = Paragraph(new_p, paragraph._parent)
    new_paragraph.text = text
    return new_paragraph


def ensure_intro_paragraph(doc: Document, prefix: str, text: str, after) -> Paragraph:
    existing = next(
        (paragraph for paragraph in doc.paragraphs if paragraph.text.startswith(prefix)),
        None,
    )
    if existing is not None:
        existing.text = text
        return existing
    return insert_paragraph_after(after, text)


def prepare_embedded_figure(source: Path) -> Path:
    try:
        relative = Path("direction") / source.relative_to(FIGURE_ROOT).with_suffix(".jpg")
    except ValueError:
        relative = Path("relations") / source.relative_to(RELATION_FIGURE_ROOT).with_suffix(".jpg")
    destination = EMBEDDED_FIGURE_ROOT / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        if image.mode in {"RGBA", "LA"}:
            canvas = Image.new("RGB", image.size, "white")
            canvas.paste(image, mask=image.getchannel("A"))
            image = canvas
        else:
            image = image.convert("RGB")
        if image.width > 2200:
            height = round(image.height * 2200 / image.width)
            image = image.resize((2200, height), Image.Resampling.LANCZOS)
        image.save(destination, "JPEG", quality=91, subsampling=0, optimize=True)
    return destination


def section_body_slots(doc: Document, heading: str):
    heading_index = next(
        i for i, paragraph in enumerate(doc.paragraphs) if paragraph.text.strip() == heading
    )
    caption_index = next(
        i
        for i in range(heading_index + 1, min(heading_index + 6, len(doc.paragraphs)))
        if doc.paragraphs[i].text.strip().startswith("图：")
    )
    stop_index = next(
        (
            i
            for i in range(caption_index + 1, len(doc.paragraphs))
            if doc.paragraphs[i].style.name.startswith("Heading")
            and doc.paragraphs[i].text.strip()
        ),
        len(doc.paragraphs),
    )
    slots = [
        doc.paragraphs[i]
        for i in range(caption_index + 1, stop_index)
        if doc.paragraphs[i].text.strip()
    ]
    return heading_index, caption_index, slots


def orientation_line(row: dict[str, str], extra: str = "") -> str:
    nodes = int(row["n_nodes"])
    anchors = int(row["n_exact_anchor_nodes"])
    coverage = float(row["direction_coverage"]) * 100
    if coverage == 0:
        core = (
            f"方向与分辨率：正式 component 含 {nodes} 个 metacell 节点，其中 {anchors} 个为 exact anchors；"
            "所有节点均为锚点且不存在可定向边，因此不能建立近锚点—中段—远端顺序。"
        )
    else:
        core = (
            f"方向与分辨率：正式 component 含 {nodes} 个 metacell 节点和 {anchors} 个 exact anchors；"
            f"exact-anchor-constrained 候选方向覆盖 {coverage:.1f}% 的边。"
            "下文“近锚点/中段/远端”仅表示相对结构方向，不等同于实验时间、谱系或因果顺序。"
        )
    return core + extra


def main() -> None:
    evidence = load_evidence()
    doc = Document(SOURCE)

    doc.core_properties.title = "NicheForest v7.8.1 all7 完整代表性轨迹生物学过程解释"
    doc.core_properties.subject = (
        "基于冻结 A0 轨迹、exact-anchor 约束方向层和 exact-mapping 泛型关系层的轨迹解释"
    )
    doc.core_properties.comments = (
        "正式方法为 V7_8_1_EXACT_MAPPING_GENERIC_RELATION_LAYER_FROZEN；"
        "解释对象为 representative component，root 仅为 exact structural anchor。"
    )
    for section in doc.sections:
        header_paragraph = next(
            (paragraph for paragraph in section.header.paragraphs if paragraph.text.strip()),
            section.header.paragraphs[0],
        )
        header_paragraph.text = "NicheForest v7.8.1 | all7 代表性轨迹生物学过程解释"

    doc.paragraphs[0].text = "代表性轨迹与数据集概览（v7.8.1 正式冻结版）"
    scope_text = (
        "报告范围与判定原则：本报告解释 7 个数据集中的 20 条正式 representative trajectory "
        "systems，而不是 root cluster 本身。正式方法冻结为 "
        "V7_8_1_EXACT_MAPPING_GENERIC_RELATION_LAYER_FROZEN：A0 轨迹层含 20 个 root-conditioned "
        "systems 和 45,034 条内部边；关系层作为独立 exact-mapping 跨树层存在，"
        "不新增、不删除也不重排 A0 内部轨迹边。"
        "每个 root 仅提供 exact structural anchors；解释对象始终是该 root 的 U-mass 最大正式 "
        "component。过程判定联合使用冻结 A0 结构、"
        "cell-to-metacell 精确映射、原始 h5ad 重新聚合后的节点表达、预注册基因程序、"
        "按冻结 A0 pseudotime 重新计算的近锚点—中段—远端变化、compartment "
        "composition 及样本/扰动混杂审计。20 个代表 component 的节点集合与上一版逐条完全一致，"
        "过程身份因此保留；内部方向和显示接口已从冻结 A0 独立重算。"
    )
    scope_paragraph = ensure_intro_paragraph(
        doc, "报告范围与判定原则：", scope_text, doc.paragraphs[0]
    )
    direction_text = (
        "方向与图示说明：星号为 component 内权重最高的 representative exact-root anchor，"
        "小圆点为其余 exact anchors。箭头来自不进一步改变冻结 A0 拓扑的 "
        "exact-anchor-constrained direction layer；深色表示早期/更接近锚点，浅色表示"
        "晚期/更远。overview 中细胞色相表示 maximal-U root，同一 root 内再用深浅表示"
        "伪时间；单 root 图仅用该 root 的单色深浅梯度，无关细胞为灰色。该方向用于组织表达变化，"
        "不是 RNA velocity、真实时间、谱系追踪或因果证据。not_inferred 边保持未定向，"
        "不会被解释为失败或被人为删除。"
    )
    ensure_intro_paragraph(
        doc, "方向与图示说明：", direction_text, scope_paragraph
    )

    overview_rows = [
        ["数据集", "代表性轨迹数", "已完成节点级解释", "主要轨迹级生物学过程", "方向状态"],
        ["GSE 项目数据", "4", "4", "周血管/内皮缺氧重塑；两类T细胞效应状态重排", "部分候选方向"],
        ["GSE193460", "2", "2", "方向未解析的肺泡-毛细血管内皮状态对；肿瘤上皮代谢-间质适应", "1条部分、1条未解析"],
        ["GSE245582", "3", "3", "黑色素谱系肿瘤的IFN相关、固醇代谢及应激/间质适应状态轴", "部分约束方向；受模型/处理组成影响"],
        ["Xenium breast", "3", "3", "腔面样增殖状态向CLDN4/CEACAM6/KLF5高表达上皮状态重塑；两条记忆样→细胞毒T细胞状态变化", "部分候选方向"],
        ["Xenium lung", "3", "3", "增殖/未分化气道样上皮→修复、部分肺泡样状态", "部分候选方向"],
        ["Xenium melanoma", "2", "2", "活化基质成纤维细胞；黑色素瘤互作型髓系状态", "部分候选方向"],
        ["Xenium pancreatic", "3", "3", "导管上皮→T细胞生态位；导管炎症→分泌/修复状态", "低覆盖候选方向"],
    ]
    for r, values in enumerate(overview_rows):
        for c, value in enumerate(values):
            set_cell_text(doc.tables[0].cell(r, c), value)

    overview_updates = {
        "GSE 项目数据": (
            "结构概况：冻结 A0 含 206 个带边的 root-specific components；本报告展示 4 条最大 U-mass component。节点级方向和表达分析不改变任何冻结边。",
            "数据集层面过程：周血管收缩状态依次叠加缺氧和炎症/抗原呈递；两条T细胞结构分别表现为细胞毒/检查点增强及细胞毒向辅助-共刺激/记忆样平衡转移；内皮结构表现为缺氧-应激性血管重塑。",
            "图：GSE 的 exact-anchor 候选方向代表性结构总览。",
        ),
        "GSE193460（KP 小鼠肺癌空间转录组）": (
            "结构概况：冻结 A0 含 3 个带边的 root-specific components；展示 2 条最大 U-mass component。C17 component 仅含两个 exact-anchor 节点，故不具备可排序方向。",
            "数据集层面过程：C17 为方向未解析的肺泡-毛细血管内皮状态对；C18 为肿瘤上皮从氨基酸/祖细胞样应激状态向缺氧-糖酵解、间质及 ECM 重塑适应的结构变化。",
            "图：GSE193460 的 exact-anchor 候选方向代表性结构总览；C17 因无可定向边而无箭头。",
        ),
        "GSE245582 空间转录组": (
            "结构概况：冻结 A0 含 11 个带边的 root-specific components；展示 3 条最大 U-mass component。三条结构均保留，不因功能相近而合并。",
            "数据集层面过程：三条黑色素谱系肿瘤结构并非简单重复的“IFN轨迹”，而分别呈现IFN相关与固醇代谢适应状态之间的结构轴、固醇代谢与SPP1/应激-间质适应状态轴，以及IFN/黑色素程序与氧化应激-ECM适应状态轴。这里的结构方向不等同于治疗时间顺序。",
            "图：GSE245582 的 exact-anchor 候选方向代表性结构总览。",
        ),
        "Xenium breast": (
            "结构概况：冻结 A0 含 41 个带边的 root-specific components；展示 3 条最大 U-mass component。",
            "数据集层面过程：一条腔面样上皮结构由FOXA1/GATA3/MLPH高、代谢/增殖活跃状态延伸至CLDN4/CEACAM6/KLF5高、增殖降低的上皮重塑状态；现有panel不支持把后者直接命名为更高分化状态。两条独立T细胞结构均由IL7R/CCR7/SELL记忆样状态转向CD8/NK样细胞毒效应状态。",
            "图：xenium_breast 的 exact-anchor 候选方向代表性结构总览。",
        ),
        "Xenium lung": (
            "结构概况：冻结 A0 含 48 个带边的 root-specific components；展示 3 条最大 U-mass component。所有解释均来自整个 component，未使用 root C08 单细胞表达代替轨迹证据。",
            "数据集层面过程：三条结构均保留EPCAM/KRT7上皮身份，并从增殖/未分化气道样状态转向CFTR/ELF5/TNC/PDPN/PROX1相关修复与部分肺泡样状态；377基因panel不足以确认具体亚型或恶性身份。",
            "图：xenium_lung 的 exact-anchor 候选方向代表性结构总览。",
        ),
        "Xenium melanoma": (
            "结构概况：冻结 A0 含 15 个带边的 root-specific components；展示 2 条最大 U-mass component。",
            "数据集层面过程：成纤维细胞结构由COL6/LUM胶原基质状态转向POSTN/FAP/INHBA活化重塑状态；髓系结构由炎症/吞噬型巨噬细胞状态转向与黑色素瘤接触、色素相关的髓系状态。",
            "图：xenium_melanoma 的 exact-anchor 候选方向代表性结构总览。",
        ),
        "Xenium pancreatic": (
            "结构概况：冻结 A0 含 123 个带边的 root-specific components；展示 3 条最大 U-mass component。方向覆盖率为37%–51%，故仅作有限方向解释。",
            "数据集层面过程：一条结构描述导管样上皮与细胞毒T细胞区域之间的多compartment空间生态路径；另一条描述炎症性导管与内分泌信号混合的空间状态轴，不作为导管细胞转分化证据；第三条为炎症/补体型导管相关的上皮修复/应激状态轴。",
            "图：xenium_pancreatic 的 exact-anchor 候选方向代表性结构总览。",
        ),
    }
    for heading, (structure, process, caption) in overview_updates.items():
        h = next(i for i, p in enumerate(doc.paragraphs) if p.text.strip() == heading)
        doc.paragraphs[h + 1].text = structure
        doc.paragraphs[h + 2].text = process
        cap = next(
            p
            for p in doc.paragraphs[h + 3 : h + 7]
            if p.text.strip().startswith("图：")
        )
        cap.text = caption

    trajectories = [
        {
            "old_heading": "轨迹 GSE-A — 周血管收缩与肌成纤维样基质重塑",
            "heading": "轨迹 GSE-A — 周血管收缩状态向缺氧-炎症性重塑",
            "key": ("GSE", "C08", 10),
            "caption": "图：GSE-A（root C08，component #10）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "ACTA2/PDGFRB收缩性周血管状态在保持身份的同时，先出现缺氧/代谢适应，随后叠加干扰素、抗原呈递和损伤修复信号，构成收缩性微环境细胞的炎症-基质重塑过程。",
            "body": [
                "近锚点状态：ACTA2、PDGFRB、PKM、TGFBI、FN1及YAP1/WWTR1较高，支持收缩性周血管/血管平滑肌样或肌成纤维样状态；现有panel不能在这些近缘身份之间精确区分。",
                "中段变化：CA9、VEGFA、PDK1、FN1和COL5A1增强，提示低氧感知、糖酵解适应及基质重塑被叠加到原有收缩程序上。",
                "远端状态：PDGFRB/ACTA2仍保留，同时BST2、IFNGR2、HLA-DRA等上升；干扰素应答与抗原呈递程序分别增加约0.75和0.72个标准化单位，提示炎症感知和免疫沟通增强。",
                "组成与混杂：三个结构阶段均由perivascular_smooth_muscle compartment主导，未见细胞大类替换，因此变化更符合固定身份背景中的功能状态重塑。",
                "生物学过程判定：该结构最合理地解释为收缩性周血管/肌成纤维样细胞由稳态收缩向缺氧适应，再向炎症-抗原呈递和修复性基质重塑延伸的状态连续体，而不是pericyte→CAF的谱系转换。",
                "论文可用表述：GSE-A显示收缩性周血管细胞在保留ACTA2/PDGFRB身份的同时，沿结构逐步获得低氧代谢、炎症感知和基质重塑特征，提示肿瘤微环境中血管支持细胞的应激适应。候选方向不证明真实时间或因果顺序。",
            ],
        },
        {
            "old_heading": "轨迹 GSE-B — T细胞效应活化-细胞毒反应 I",
            "heading": "轨迹 GSE-B — T细胞细胞毒效应与检查点协同增强",
            "key": ("GSE", "C48", 2),
            "caption": "图：GSE-B（root C48，component #2）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "T细胞身份持续稳定，细胞毒效应、检查点、干扰素与增殖程序向远端共同增强，代表活化效应T细胞的功能强化，而非被确定为耗竭进展。",
            "body": [
                "近锚点状态：TRAC、CD2、CD8A、GNLY、GZMB和TIGIT共同表达，表明起始结构已是活化的细胞毒T细胞状态，而非静息初始T细胞。",
                "中段变化：T-cell core、细胞毒及干扰素相关基因持续组织，未观察到主要细胞身份被另一compartment取代。",
                "远端状态：细胞毒程序增加约0.96个标准化单位，T细胞身份、checkpoint和干扰素程序同步上升；这更符合效应功能增强并伴负反馈调节，而非单一“耗竭终点”。",
                "组成与混杂：三个阶段均以lymphoid/T-cell composition为主，支持在同一免疫谱系背景中解释功能变化。",
                "生物学过程判定：该轨迹代表细胞毒T细胞由既有活化状态进一步增强杀伤效应，同时启动TIGIT等检查点和干扰素/增殖反应的功能连续体。",
                "论文可用表述：GSE-B揭示一条T细胞效应强化结构，其中CD8/GNLY/GZMB相关杀伤程序与checkpoint-associated信号共同增强，提示持续活化下的效应输出与抑制性反馈并存；该结果不足以单独定义经典耗竭或谱系转换。",
            ],
        },
        {
            "old_heading": "轨迹 GSE-C — T细胞效应活化-细胞毒反应 II",
            "heading": "轨迹 GSE-C — 细胞毒T状态向辅助/共刺激-记忆样平衡转移",
            "key": ("GSE", "C47", 0),
            "caption": "图：GSE-C（root C47，component #0）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "该结构从CD8/GZMB/GNLY主导的细胞毒状态转向CD28/CD40LG/CD4/ICOS较高的辅助、共刺激和记忆样状态，反映T细胞功能平衡重排，而非CD8→CD4谱系转换。",
            "body": [
                "近锚点状态：CD8A、GZMB、GNLY、CCL5和TIGIT较高，支持细胞毒效应T细胞背景。",
                "中段变化：T细胞核心身份持续存在，细胞毒程序开始减弱，激活、代谢与干扰素相关状态逐步叠加。",
                "远端状态：CD28、CD40LG、CD4、ICOS和CD5升高；T细胞身份与记忆样程序分别增加约0.50和0.40个标准化单位，而细胞毒程序轻度下降。",
                "组成与混杂：全程由lymphoid/T-cell compartment主导；候选方向覆盖54.6%，因此端点变化可信度低于GSE-B，未定向分支不作顺序解释。",
                "生物学过程判定：该轨迹更符合T细胞从细胞毒效应偏向辅助/共刺激和记忆样激活平衡的功能重排。",
                "论文可用表述：GSE-C展示与GSE-B结构独立的T细胞状态变化：近锚点富集CD8/GZMB/GNLY，而远端富集CD28/CD40LG/ICOS及记忆样程序。该差异描述功能状态权重变化，不表示CD8细胞转分化为CD4细胞。",
            ],
        },
        {
            "old_heading": "轨迹 GSE-D — 血管内皮激活与血管重塑相关过程",
            "heading": "轨迹 GSE-D — 分化内皮向缺氧-应激性血管重塑",
            "key": ("GSE", "C29", 0),
            "caption": "图：GSE-D（root C29，component #0）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "内皮身份持续存在，但VWF/PECAM1/ENG等分化血管标志减弱，PDK1/CA9/VEGFA/PLOD2及应激-ECM程序增强，支持缺氧相关的内皮重塑状态。",
            "body": [
                "近锚点状态：ENG、KDR、FLT4、VWF和FLT1构成完整血管内皮标志组合，代表分化程度较高的血管结构状态。",
                "中段变化：PDK1、PLOD2、VEGFA、CA9和SOX9增强，提示低氧代谢适应、胶原加工和血管生长因子响应被激活。",
                "远端状态：缺氧/糖酵解、应激及EMT/间质样程序分别增加约0.66、0.45和0.32个标准化单位，而VWF、PECAM1和ENG减弱但内皮大类身份仍保留。",
                "组成与混杂：三个阶段均为endothelial_vascular compartment，不支持由其他细胞大类混入造成主趋势。",
                "生物学过程判定：该结构代表分化血管内皮向缺氧-应激响应和ECM重塑状态偏移，具有angiogenic-associated特征，但横截面表达不能证明正在发生新生血管形成。",
                "论文可用表述：GSE-D显示内皮细胞沿结构由VWF/ENG/FLT1高表达状态转向CA9/PDK1/VEGFA/PLOD2相关低氧与重塑状态，提示肿瘤血管内皮的应激适应；该结果不等同于经时验证的血管生成过程。",
            ],
        },
        {
            "old_heading": "轨迹 GSE193460-A — 肺泡-毛细血管内皮特化",
            "heading": "轨迹 GSE193460-A — 方向未解析的肺泡-毛细血管内皮状态对",
            "key": ("GSE193460", "C17", 1),
            "caption": "图：GSE193460-A（root C17，component #1）的空间与 UMAP结构；该component无可定向边。",
            "callout": "该component仅含两个exact-anchor节点，支持肺泡-毛细血管生态位中的内皮状态，但不支持把它写成具有起点和终点的有序特化轨迹。",
            "body": [
                "结构证据：该component仅含2个metacell节点，二者均为exact anchors；没有可从锚点向外传播的边，因此方向覆盖率为0。",
                "身份证据：PECAM1、VWF、KDR、EMCN、ESAM、ENG和PLVAP等成套内皮标志，以及EPAS1、RAMP2、CD36等毛细血管相关信号，支持alveolar-capillary endothelial生态位。",
                "肺泡相关语境：AGER、SFTPB等信号提示该内皮结构位于肺泡相关生态环境，但不能据此把内皮节点解释为肺泡上皮或证明内皮分化方向。",
                "组成与混杂：两个节点均为endothelial_vascular，样本由KP_1–KP_4共同贡献；小结构规模限制了内部异质性和方向推断。",
                "生物学过程判定：最严格的结论是“肺泡-毛细血管内皮状态对/结构维持候选”，而不是“肺泡毛细血管内皮特化进程”。",
                "论文可用表述：GSE193460-A由成套毛细血管内皮程序支持，代表肺泡-毛细血管生态位中的内皮结构状态；由于component仅含两个exact-anchor节点且无可定向边，本研究不赋予其早—晚顺序或特化方向。",
            ],
        },
        {
            "old_heading": "轨迹 GSE193460-B — 肿瘤上皮缺氧-糖酵解适应",
            "heading": "轨迹 GSE193460-B — 肿瘤上皮代谢应激向缺氧-间质重塑适应",
            "key": ("GSE193460", "C18", 0),
            "caption": "图：GSE193460-B（root C18，component #0）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "肿瘤上皮由氨基酸合成/祖细胞样应激状态转向缺氧-糖酵解、间质及ECM重塑状态，并伴肺泡样特征丢失；该变化与KO和样本构成显著相关。",
            "body": [
                "近锚点状态：Tumor细胞占主导，PSAT1、PSPH、ASNS和MTHFD2较高，提示丝氨酸/一碳代谢与祖细胞样应激；同时保留部分肺泡相关表达。",
                "中段变化：糖酵解、低氧感知和应激程序开始增强，肿瘤上皮身份持续存在。",
                "远端状态：缺氧/糖酵解、EMT/间质样和ECM程序分别增加约1.44、1.17和1.07个标准化单位，肺泡I/II型样及内皮程序显著降低。",
                "组成与混杂：近锚点阶段约85%为Control，而远端主要由Tgfbr2_KO和Ifngr2_KO贡献；KP3/KP4样本亦明显富集。因此结构方向同时编码生物状态与实验条件差异。",
                "生物学过程判定：该轨迹支持肿瘤上皮从合成代谢/祖细胞样应激状态向低氧、糖酵解和间质-ECM适应转移，并伴组织特异性肺泡特征减弱。",
                "论文可用表述：GSE193460-B呈现肿瘤上皮代谢与表型重塑，从PSAT1/PSPH/ASNS相关合成代谢状态延伸至低氧-糖酵解和间质/ECM程序增强状态。由于远端富集受体KO与特定样本，该结构不能被写成未经干预的自然肿瘤时间进展或确定的侵袭路径。",
            ],
        },
        {
            "old_heading": "轨迹 GSE245582-A — 黑色素谱系肿瘤细胞干扰素应答 I",
            "heading": "轨迹 GSE245582-A — IFN相关与固醇代谢适应状态之间的结构轴",
            "key": ("GSE245582", "C41", 1),
            "caption": "图：GSE245582-A（root C41，component #1）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "该黑色素谱系肿瘤结构连接IFN相关/黑色素身份状态与胆固醇-固醇合成及适应性重塑状态；模型、处理和时间点组成不允许把这一结构方向写成普遍的治疗后时间顺序。",
            "body": [
                "近锚点状态：MET、TYRP1及肿瘤metadata支持黑色素谱系肿瘤背景；锚点主要来自T3/T4处理样本。",
                "中段变化：DCT、TYRP1与IFI6、IFITM3并存，形成黑色素谱系身份与IFN响应共存的过渡状态。",
                "远端状态：TMEM97、MVD、MSMO1、ACAT2和HMGCR等固醇/胆固醇合成基因升高，并出现S100A4；黑色素程序轻度降低，IFN变化较弱且非严格单调。",
                "组成与混杂：远端更多来自未处理TC/T2，近锚点更偏T3/T4；模型、处理和时间点与结构位置相关，不能把方向直接解释为治疗后的细胞时间轨迹。",
                "生物学过程判定：该结构支持IFN相关/黑色素身份状态与低黑色素身份、固醇代谢及适应性重塑状态之间的有序结构关联，而非已验证的单一IFN诱导过程。",
                "论文可用表述：GSE245582-A呈现IFN相关状态与胆固醇/固醇生物合成、黑色素身份减弱之间的结构轴，提示代谢适应与表型可塑性；模型和处理组成限制了时间与因果解释。",
            ],
        },
        {
            "old_heading": "轨迹 GSE245582-B — 黑色素谱系肿瘤细胞干扰素应答 II",
            "heading": "轨迹 GSE245582-B — 固醇代谢与SPP1-应激/间质适应状态轴",
            "key": ("GSE245582", "C00", 1),
            "caption": "图：GSE245582-B（root C00，component #1）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "该黑色素瘤结构连接CST2/PLA1A/CTHRC1相关状态、固醇合成高表达区段与SPP1/HPGD/CYGB/CRYAB相关应激-间质适应状态；不将其写成普遍的治疗后进化顺序。",
            "body": [
                "近锚点状态：CST2、PLA1A、CTHRC1和FABP5较高，提示侵袭相关基质接触、脂质利用与应激背景。",
                "中段变化：MVD、TM7SF2、HMGCR、DHCR7和ACAT2集中增强，形成明显的固醇生物合成过渡状态。",
                "远端状态：SPP1、HPGD、CYGB、CRYAB和C1QTNF3增强；应激与EMT/间质样程序分别增加约0.47和0.55，IFN仅轻度增加。",
                "组成与混杂：近锚点几乎由WM4237贡献，远端主要由WM4007并伴T4富集；模型和条件差异与方向高度相关。",
                "生物学过程判定：该结构支持脂质/基质相关、固醇代谢及SPP1和细胞保护程序较高的应激-间质适应状态之间的有序结构关联。",
                "论文可用表述：GSE245582-B显示固醇合成高表达区段连接两类黑色素瘤适应状态，SPP1、CYGB、CRYAB及间质样程序在结构远端富集。由于梯度强烈受模型和处理构成影响，不将其宣称为普遍的治疗后进化顺序。",
            ],
        },
        {
            "old_heading": "轨迹 GSE245582-C — 黑色素谱系肿瘤细胞干扰素应答 III",
            "heading": "轨迹 GSE245582-C — IFN/黑色素程序与氧化应激-ECM适应状态轴",
            "key": ("GSE245582", "C08", 1),
            "caption": "图：GSE245582-C（root C08，component #1）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "IFN及黑色素谱系程序在结构中段出现局部高点，而SLC7A11/IGFBP2/SPARCL1相关氧化应激与ECM适应在另一端增强；“中段峰值”是结构描述，不是实测时间动态。",
            "body": [
                "近锚点状态：CST2、PLA1A和HMGCS1较高，提示基质接触和甲羟戊酸/脂质代谢背景。",
                "中段变化：IFI/IFITM相关IFN程序及DCT/TYRP1等黑色素谱系程序同步达到局部高点，形成短暂的IFN-responsive melanocytic state。",
                "远端状态：NPTX2、SPARCL1、SLC7A11、IGFBP2和BMPR2增强，IFN和黑色素程序回落，而应激与ECM相关特征增加。",
                "组成与混杂：三个阶段的模型、时间点和处理比例不同，方向同时反映条件选择；因此“短暂”仅指结构中段峰值，不等同于真实动态采样。",
                "生物学过程判定：该轨迹支持IFN/黑色素分化状态与抗氧化、存活及ECM适应状态之间的结构性关联。",
                "论文可用表述：GSE245582-C中，IFN和黑色素谱系程序在结构中段共现，SLC7A11/IGFBP2/SPARCL1相关应激-ECM适应在远端增强，提示黑色素瘤细胞的状态可塑性；该结论不替代纵向治疗验证。",
            ],
        },
        {
            "old_heading": "轨迹 breast-A — 腔面样上皮增殖与状态重塑",
            "heading": "轨迹 breast-A — 腔面样增殖状态向CLDN4/CEACAM6/KLF5高表达上皮状态重塑",
            "key": ("xenium_breast", "C13", 1),
            "caption": "图：breast-A（root C13，component #1）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "FOXA1/GATA3/MLPH高、代谢/增殖活跃的腔面样上皮状态沿结构延伸至CLDN4/CEACAM6/KLF5高、增殖降低的上皮重塑状态；后者不被直接等同为更高分化。",
            "body": [
                "近锚点状态：FASN、EPCAM、MLPH、KRT8、FOXA1、CDH1和GATA3较高，支持代谢活跃的腔面样上皮身份；细胞周期程序亦较高。",
                "中段变化：上皮身份保持，腔面样程序持续，同时增殖和代谢权重逐步重排。",
                "远端状态：CLDN4、CEACAM6、KLF5、KRT15和TACSTD2升高；整体上皮程序增加约0.29，而细胞周期程序下降约0.22。",
                "组成与混杂：全程为tumor_epithelial宽泛compartment，但该内部名称不等于已由CNV或病理确认的恶性细胞。",
                "生物学过程判定：该结构代表腔面样乳腺上皮由FOXA1/GATA3/MLPH高、增殖/代谢活跃状态向细胞连接增强、CLDN4/CEACAM6/KLF5高表达的上皮重塑状态转移，并伴轻度基底样特征增加。",
                "论文可用表述：breast-A显示腔面样上皮在保持EPCAM/KRT8/CDH1身份的同时，由增殖活跃、FOXA1/GATA3/MLPH高状态转向CLDN4/CEACAM6/KLF5高表达的上皮重塑状态。现有panel不足以确定乳腺分子亚型、恶性身份或真实分化方向。",
            ],
        },
        {
            "old_heading": "轨迹 breast-B — T细胞活化-记忆-细胞毒状态 I",
            "heading": "轨迹 breast-B — 记忆/归巢样T细胞向CD8/NK样细胞毒效应状态 I",
            "key": ("xenium_breast", "C00", 13),
            "caption": "图：breast-B（root C00，component #13）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "IL7R/CCR7/LTB/SELL/CXCR4记忆和归巢样T细胞状态转向KLRD1/CD8A/CCL5/NKG7/KLRC1高的细胞毒效应状态。",
            "body": [
                "近锚点状态：IL7R、CCR7、LTB、SELL和CXCR4较高，支持记忆样、归巢和局部存活相关T细胞状态。",
                "中段变化：T细胞核心身份维持，记忆/归巢程序逐步降低，细胞毒分子开始增强。",
                "远端状态：KLRD1、CD8A、CCL5、NKG7和KLRC1升高；细胞毒程序增加约0.76，记忆样程序下降约0.63个标准化单位。",
                "组成与混杂：三个阶段均为lymphoid compartment，变化不是由上皮或髓系细胞替换造成。",
                "生物学过程判定：该轨迹代表记忆/归巢样T细胞向CD8/NK样细胞毒效应状态的功能极化；KLRD1/NKG7增加不证明T细胞转化为NK细胞。",
                "论文可用表述：breast-B沿结构呈现IL7R/CCR7/SELL记忆样程序下降及CD8A/CCL5/NKG7细胞毒程序增强，支持肿瘤免疫生态位中T细胞由记忆/归巢样向效应杀伤状态偏移，但不推断CD4→CD8或T→NK谱系转换。",
            ],
        },
        {
            "old_heading": "轨迹 breast-C — T细胞活化-记忆-细胞毒状态 II",
            "heading": "轨迹 breast-C — 记忆/归巢样T细胞向CD8/NK样细胞毒效应状态 II",
            "key": ("xenium_breast", "C21", 22),
            "caption": "图：breast-C（root C21，component #22）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "第二条结构独立的IL7R/CCR7/SELL记忆样到CD8A/KLRD1/CCL5/NKG7细胞毒效应转移，表明相似免疫过程可在不同空间结构中平行出现。",
            "body": [
                "近锚点状态：IL7R、CCR7、SELL和CXCR4较高，支持记忆/归巢样T细胞状态。",
                "中段变化：T细胞身份持续稳定，记忆样特征降低，效应杀伤相关表达逐步增强。",
                "远端状态：CD8A、KLRD1、CCL5和NKG7升高；细胞毒程序增加约0.83，记忆样程序下降约0.56个标准化单位。",
                "组成与混杂：全程为lymphoid compartment；该component与breast-B空间和结构独立，不能因过程标签相同而合并。",
                "生物学过程判定：该轨迹是第二条平行的记忆/归巢样T细胞向CD8/NK样细胞毒效应状态的功能连续体。",
                "论文可用表述：breast-C独立复现了IL7R/CCR7/SELL下降与CD8A/KLRD1/CCL5/NKG7增强的免疫状态变化，提示相似的T细胞效应极化可在不同空间生态位中重复组织；相似标签不代表同一条生物学轨迹。",
            ],
        },
        {
            "old_heading": "轨迹 lung-A — 增殖相关肺上皮状态 I",
            "heading": "轨迹 lung-A — 增殖/未分化气道样上皮向修复-部分肺泡样状态",
            "key": ("xenium_lung", "C02", 1),
            "caption": "图：lung-A（root C02，component #1）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "EPCAM/KRT7/GPRC5A/MYC高的增殖/未分化气道样上皮，经CFTR/ELF5过渡，转向TNC/PDPN/PROX1/CFB相关修复和部分肺泡样状态。",
            "body": [
                "近锚点状态：EPCAM、KRT7、GPRC5A、MYC、MALL和COL17A1较高，支持增殖/未分化的气道样上皮背景。",
                "中段变化：CFTR、CYP2B6、ELF5和NTN4增强，提示分泌/气道样程序及上皮-基质沟通被重排。",
                "远端状态：TNC、PDPN、PROX1、CFB和NTN4升高，而EPCAM/KRT7仍保留；部分AT1-like及补体/炎症程序分别增加约0.47和0.40。",
                "组成与混杂：全程由epithelial compartment主导；h5ad无独立细胞类型、病理区域、CNV或恶性评分。",
                "生物学过程判定：该结构代表增殖/未分化气道样上皮向修复-重塑及部分肺泡样表型偏移，但不是被完整marker panel确认的AT1、AT2、club或basal分化。",
                "论文可用表述：lung-A从EPCAM/KRT7/GPRC5A/MYC高状态延伸至CFTR/ELF5/TNC/PDPN/PROX1相关修复和部分肺泡样状态，提示肺上皮损伤适应与重塑。377基因panel不足以确认具体亚型或恶性身份。",
            ],
        },
        {
            "old_heading": "轨迹 lung-B — 增殖型上皮与部分纤毛样状态",
            "heading": "轨迹 lung-B — 增殖型上皮退出细胞周期并获得修复/肺泡样特征",
            "key": ("xenium_lung", "C08", 0),
            "caption": "图：lung-B（root C08，component #0）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "整个正式component的节点证据显示，EPCAM/KRT7/MYC/COL17A1高的增殖型上皮沿结构降低细胞周期，并获得TNC/CFB/PDPN/PROX1相关修复和部分肺泡样特征。",
            "body": [
                "近锚点状态：整个component近锚点节点富集EPCAM、KRT7、MYC、COL17A1和GPRC5A，细胞周期程序较高，支持增殖型上皮状态。",
                "中段变化：CFTR、ELF5、NTN4和TNC增强，提示分泌/修复相关上皮程序出现。",
                "远端状态：TNC、CFB、PDPN、PROX1和PCSK2增强；细胞周期程序下降约0.25，部分AT1-like程序增加约0.40，上皮身份仅轻度减弱。",
                "证据纠正：本结论完全基于正式component #0的节点表达，不再使用root C08细胞中FOXJ1阳性比例。旧版“部分纤毛样状态”不能作为该轨迹的正式解释。",
                "组成与混杂：全程为epithelial compartment；缺少独立细胞类型、病理区域、全转录组参考和CNV/恶性评分。",
                "生物学过程判定：该轨迹代表增殖型肺上皮退出细胞周期并获得修复/重塑和部分肺泡样特征，而不是已证实的纤毛细胞分化。",
                "论文可用表述：lung-B沿正式component由MYC/COL17A1相关增殖上皮状态转向TNC/CFB/PDPN/PROX1相关修复-肺泡样状态，并伴细胞周期降低。当前panel不足以确定具体上皮亚型或恶性身份。",
            ],
        },
        {
            "old_heading": "轨迹 lung-C — 增殖相关肺上皮状态 II",
            "heading": "轨迹 lung-C — 气道样上皮向CFTR/ELF5相关炎症-修复状态重塑",
            "key": ("xenium_lung", "C03", 3),
            "caption": "图：lung-C（root C03，component #3）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "EPCAM/KRT7/MALL/GPRC5A高的气道样上皮向CFTR/ELF5/NTN4/TNC/PDPN/CFB相关分泌、炎症和修复状态重塑。",
            "body": [
                "近锚点状态：EPCAM、KRT7、MALL、GPRC5A和COL17A1较高，支持气道样上皮背景。",
                "中段变化：CFTR、NTN4、TNC、ELF5和CYP2B6增强，提示分泌代谢与上皮-基质互作增加。",
                "远端状态：PROX1、PDPN和CFB等修复/炎症相关信号持续，ductal/secretory-like和部分AT1-like程序均增加约0.46；细胞周期轻度增加。",
                "组成与混杂：三个阶段均为epithelial compartment；该结构与lung-A/B独立，不能仅因共享基因而合并。",
                "生物学过程判定：该轨迹代表气道样上皮向CFTR/ELF5相关的分泌-炎症/修复状态重塑，并伴不完整的肺泡样特征；当前数据不支持“CFTR/ELF5介导”这一因果表述。",
                "论文可用表述：lung-C从EPCAM/KRT7/MALL/GPRC5A高的气道样上皮状态转向CFTR/ELF5/NTN4/TNC/PDPN/CFB相关分泌和修复状态。由于marker panel有限，本研究不将其命名为某一确定的肺上皮亚型。",
            ],
        },
        {
            "old_heading": "轨迹 melanoma-A — 成纤维细胞相关 ECM 重塑",
            "heading": "轨迹 melanoma-A — 胶原基质型向POSTN/FAP活化重塑成纤维状态",
            "key": ("xenium_melanoma", "C15", 0),
            "caption": "图：melanoma-A（root C15，component #0）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "COL6/LUM胶原基质成纤维状态经THBS2/FBLN1/MFAP4过渡，转向POSTN/FAP/PDGFRA/INHBA/ADAM12高的活化重塑状态，并伴肿瘤界面黑色素信号增加。",
            "body": [
                "近锚点状态：COL6A1/2/3、LUM、PTGDS、MMP2和FN1较高，支持胶原丰富的基质成纤维细胞状态。",
                "中段变化：THBS2、FBLN1、MFAP4、SFRP2和PDGFRB增强，提示纤维网络组织和生长因子响应。",
                "远端状态：POSTN、FAP、PDGFRA、INHBA、ADAM12和FN1较高，形成活化的基质重塑成纤维细胞表型。",
                "组成与界面审计：全程仍为stromal_fibroblast，但黑色素谱系程序向远端增加，最可能反映肿瘤-基质界面邻近或metacell混合，而非身份转换。",
                "生物学过程判定：该轨迹代表胶原基质型成纤维细胞向POSTN/FAP/INHBA相关活化重塑状态偏移。",
                "论文可用表述：melanoma-A由COL6/LUM主导的基质状态转向POSTN/FAP/PDGFRA/INHBA高的活化成纤维状态，提示黑色素瘤间质的ECM重组；远端黑色素信号不被解释为成纤维细胞转化为肿瘤细胞，也不作为肿瘤EMT证据。",
            ],
        },
        {
            "old_heading": "轨迹 melanoma-B — 巨噬细胞吞噬-脂质处理与炎症适应",
            "heading": "轨迹 melanoma-B — 炎症/吞噬型巨噬细胞向黑色素瘤互作型髓系状态",
            "key": ("xenium_melanoma", "C03", 2),
            "caption": "图：melanoma-B（root C03，component #2）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "FCER1G/CD68/AIF1/CSF1R/C1QA炎症-吞噬型髓系状态沿结构获得TYRP1/MITF/TYR/TRPM1黑色素相关信号，代表肿瘤材料摄取或空间界面互作。",
            "body": [
                "近锚点状态：FCER1G、CD68、AIF1、CSF1R、C1QA和LYZ较高，支持炎症、吞噬和脂质处理型巨噬细胞背景。",
                "中段变化：TYRP1、MITF、TYR和TRPM1等黑色素相关信号增加，同时髓系身份仍保持。",
                "远端状态：巨噬细胞核心基因继续表达，黑色素谱系程序增加约0.73；吞噬/脂质处理程序虽下降约0.35但仍处于较高水平。",
                "组成与界面审计：全程为myeloid compartment。黑色素信号最符合肿瘤色素/物质吞噬、紧密空间接触或metacell混合，而不是髓系细胞获得肿瘤谱系。",
                "生物学过程判定：该轨迹代表炎症/吞噬型巨噬细胞向黑色素瘤互作、色素相关的髓系状态偏移。",
                "论文可用表述：melanoma-B显示巨噬细胞在保留FCER1G/CD68/CSF1R/C1QA身份的同时，沿结构获得TYRP1/MITF/TYR相关黑色素信号，提示肿瘤材料摄取或空间界面互作；绝不解释为巨噬细胞向黑色素瘤细胞转分化。",
            ],
        },
        {
            "old_heading": "轨迹 pancreatic-A — 导管样上皮-淋巴混合生态位",
            "heading": "轨迹 pancreatic-A — 导管-免疫多compartment空间生态轨迹",
            "key": ("xenium_pancreatic", "C22", 2),
            "caption": "图：pancreatic-A（root C22，component #2）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "结构连接EPCAM/KRT7/CFTR导管上皮占优区域、上皮-淋巴混合区与CD3/CD8/CCL5/PRF1高的细胞毒T细胞区域，属于多compartment空间生态路径，而非单细胞分化轨迹。",
            "body": [
                "近锚点状态：tumor_epithelial宽泛compartment约占77%，EPCAM、KRT7和CFTR较高，同时已有IL7R/CD8A/CD3E淋巴信号。",
                "中段变化：lymphoid比例升至约57%，上皮与T细胞程序并存，形成明确的空间/组成过渡区。",
                "远端状态：lymphoid约占98%，CD8A、CD3D、CD3E、CCL5和PRF1较高；T细胞身份与细胞毒程序分别增加约0.98和0.72，而上皮/导管程序显著下降。",
                "方向与混杂：候选方向仅覆盖约51%的边；该变化主要包含细胞大类组成转换，不能按单一细胞内部的分化轨迹解释。",
                "生物学过程判定：该结构连接导管样上皮边界与细胞毒T细胞富集区，属于多compartment免疫生态位，可能对应肿瘤-免疫界面。",
                "论文可用表述：pancreatic-A沿空间结构由EPCAM/KRT7/CFTR高的导管样上皮区域过渡至CD3/CD8/CCL5/PRF1高的T细胞区域，揭示上皮-免疫界面；该结果不证明上皮转分化、T细胞募集因果或特定恶性身份。",
            ],
        },
        {
            "old_heading": "轨迹 pancreatic-B — 导管样上皮补体/趋化相关状态 I",
            "heading": "轨迹 pancreatic-B — 炎症性导管与内分泌信号混合的空间状态轴",
            "key": ("xenium_pancreatic", "C40", 16),
            "caption": "图：pancreatic-B（root C40，component #16）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "该结构连接EPCAM/KRT7/CFTR与CXCL6/CFB/BIRC3高的炎症性导管区域、TNC/EDN1高表达区段及GCG/CHGA/SCGN/PCSK2相关分泌-内分泌信号混合区域；不作为导管向内分泌转分化证据。",
            "body": [
                "近锚点状态：EPCAM、KRT7、CFTR、CXCL6、CFB、FSTL3和BIRC3较高，支持具有补体/趋化和应激特征的导管样上皮。",
                "中段变化：KRT7、EDN1、TNC和LAMB3增强，提示上皮-基质互作、血管活性和修复性重塑。",
                "远端状态：EPCAM/KRT7/CFTR仍保留，同时GCG、CHGA、SCGN、PCSK2和FXYD2增强，形成分泌/内分泌相关混合表达。",
                "方向与混杂：候选方向仅覆盖约39%的边；低覆盖、靶向panel和metacell混合均可贡献远端内分泌信号。",
                "生物学过程判定：最保守的解释是炎症/补体型导管状态向分泌-内分泌相关混合生态状态转移，而不是导管细胞向内分泌细胞转分化。",
                "论文可用表述：pancreatic-B由CXCL6/CFB/BIRC3高的炎症性导管样状态延伸至GCG/CHGA/SCGN/PCSK2相关分泌-内分泌混合状态。低方向覆盖和组成混合限制了细胞内分化结论。",
            ],
        },
        {
            "old_heading": "轨迹 pancreatic-C — 导管样上皮补体/趋化相关状态 II",
            "heading": "轨迹 pancreatic-C — 炎症性导管状态向上皮修复/应激重塑",
            "key": ("xenium_pancreatic", "C04", 17),
            "caption": "图：pancreatic-C（root C04，component #17）的空间与 UMAP exact-anchor 候选方向结构。",
            "callout": "EPCAM/KRT7/CFTR与CXCL6/CFB/FSTL3高的炎症性导管状态，经DMBT1/TFF2/GPX2过渡，转向LAMB3/MET/TCIM/BIRC3相关上皮修复和存活适应。",
            "body": [
                "近锚点状态：EPCAM、KRT7、CFTR、CXCL6、CFB和FSTL3支持免疫/趋化相关导管样上皮状态。",
                "中段变化：DMBT1、LAMB3、TFF2、TMC5和GPX2增强，提示黏膜防御、抗氧化和上皮修复程序。",
                "远端状态：KRT7/EPCAM身份保持，LAMB3、MET、TCIM和BIRC3较高，支持生长因子响应、细胞存活和修复性重塑。",
                "方向与混杂：候选方向仅覆盖约37%的边，为20条结构中最低之一；未定向分支不能强行纳入早—晚叙述。",
                "生物学过程判定：该轨迹代表炎症/补体相关导管状态向上皮防御、存活与修复性重塑状态偏移。",
                "论文可用表述：pancreatic-C在保留EPCAM/KRT7/CFTR导管身份的同时，由CXCL6/CFB相关炎症状态转向DMBT1/LAMB3/MET/TCIM/BIRC3相关修复和存活适应。该结构不证明恶性进展或确定的细胞分化方向。",
            ],
        },
    ]

    callout_table_indices = [1, 2, 3, 4, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22, 24, 25, 26]
    evidence_by_root = {
        (dataset, root): row
        for (dataset, root, _component), row in evidence.items()
    }
    template_trajectory_headings = [
        paragraph.text.strip()
        for paragraph in doc.paragraphs
        if paragraph.style.name == "Heading 2" and paragraph.text.strip()
    ]
    if len(template_trajectory_headings) != len(trajectories):
        raise RuntimeError(
            "Template trajectory-section count mismatch: "
            f"expected {len(trajectories)}, found {len(template_trajectory_headings)}"
        )
    for trajectory_index, (trajectory, table_index) in enumerate(
        zip(trajectories, callout_table_indices, strict=True)
    ):
        dataset, root, _old_component = trajectory["key"]
        row = evidence_by_root[(dataset, root)]
        current_component = int(row["component_id"])
        trajectory["caption"] = re.sub(
            r"component #\d+",
            f"component #{current_component}",
            trajectory["caption"],
        )
        available_headings = {paragraph.text.strip() for paragraph in doc.paragraphs}
        if trajectory["old_heading"] in available_headings:
            lookup_heading = trajectory["old_heading"]
        elif trajectory["heading"] in available_headings:
            lookup_heading = trajectory["heading"]
        else:
            # The frozen report has undergone terminology-only revisions.  The
            # trajectory sections themselves remain in the same audited order,
            # so use the corresponding Heading 2 as a compatibility fallback.
            lookup_heading = template_trajectory_headings[trajectory_index]
        heading_index, caption_index, slots = section_body_slots(doc, lookup_heading)
        doc.paragraphs[heading_index].text = trajectory["heading"]
        doc.paragraphs[caption_index].text = trajectory["caption"]
        texts = [
            orientation_line(row),
            *trajectory["body"],
            (
                f"证据等级与溯源：节点数={row['n_nodes']}，exact-anchor节点数={row['n_exact_anchor_nodes']}，"
                f"候选方向覆盖={float(row['direction_coverage']) * 100:.1f}%；"
                f"component hash前16位={row['component_hash16']}。"
            ),
        ]
        while len(texts) > len(slots):
            texts[-2] = texts[-2] + " " + texts[-1]
            texts.pop()
        for paragraph, text in zip(slots, texts):
            paragraph.text = text
        for paragraph in slots[len(texts) :]:
            paragraph.text = ""
        set_cell_text(
            doc.tables[table_index].cell(0, 0),
            "轨迹过程判定\n" + trajectory["callout"],
        )

    figure_note = (
        "图示说明：空间与UMAP面板显示同一冻结 A0 component MST结构，仅坐标投影不同。"
        "小圆点为component内exact root anchors，大星号为权重最高的representative exact-root anchor。"
        "箭头来自不进一步改变拓扑的exact-anchor-constrained方向层；深色表示早期/近锚点，"
        "浅色表示晚期/远锚点。overview按maximal-U root分配色相，单root图使用该root的单色梯度。"
        "未定向边保持原样，方向不等同于真实时间、RNA velocity、谱系或因果关系。"
    )
    for table_index in [5, 8, 12, 16, 20, 23]:
        set_cell_text(doc.tables[table_index].cell(0, 0), figure_note)

    image_order = [
        FIGURE_ROOT / "GSE" / "GSE_exact_anchor_direction_overview_v3.png",
        FIGURE_ROOT / "GSE" / "GSE_A_C08_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "GSE" / "GSE_B_C48_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "GSE" / "GSE_C_C47_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "GSE" / "GSE_D_C29_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "GSE193460" / "GSE193460_exact_anchor_direction_overview_v3.png",
        FIGURE_ROOT / "GSE193460" / "GSE193460_A_C17_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "GSE193460" / "GSE193460_B_C18_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "GSE245582" / "GSE245582_exact_anchor_direction_overview_v3.png",
        FIGURE_ROOT / "GSE245582" / "GSE245582_A_C41_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "GSE245582" / "GSE245582_B_C00_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "GSE245582" / "GSE245582_C_C08_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "xenium_breast" / "xenium_breast_exact_anchor_direction_overview_v3.png",
        FIGURE_ROOT / "xenium_breast" / "xenium_breast_A_C13_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "xenium_breast" / "xenium_breast_B_C00_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "xenium_breast" / "xenium_breast_C_C21_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "xenium_lung" / "xenium_lung_exact_anchor_direction_overview_v3.png",
        FIGURE_ROOT / "xenium_lung" / "xenium_lung_A_C02_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "xenium_lung" / "xenium_lung_B_C08_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "xenium_lung" / "xenium_lung_C_C03_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "xenium_melanoma" / "xenium_melanoma_exact_anchor_direction_overview_v3.png",
        FIGURE_ROOT / "xenium_melanoma" / "xenium_melanoma_A_C15_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "xenium_melanoma" / "xenium_melanoma_B_C03_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "xenium_pancreatic" / "xenium_pancreatic_exact_anchor_direction_overview_v3.png",
        FIGURE_ROOT / "xenium_pancreatic" / "xenium_pancreatic_A_C22_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "xenium_pancreatic" / "xenium_pancreatic_B_C40_exact_anchor_direction_v3.png",
        FIGURE_ROOT / "xenium_pancreatic" / "xenium_pancreatic_C_C04_exact_anchor_direction_v3.png",
    ]
    drawing_paragraphs = [p for p in doc.paragraphs if p._p.xpath(".//w:drawing")]
    widths = [shape.width / 914400 for shape in doc.inline_shapes]
    if len(drawing_paragraphs) != len(image_order):
        raise RuntimeError(
            f"Figure count mismatch: {len(drawing_paragraphs)} paragraphs vs {len(image_order)} files"
        )
    for paragraph, image_path, width in zip(drawing_paragraphs, image_order, widths, strict=True):
        if not image_path.exists():
            raise FileNotFoundError(image_path)
        replace_picture(paragraph, prepare_embedded_figure(image_path), width)

    process_table = [
        ["轨迹级生物学过程", "代表性轨迹数", "出现的数据集"],
        ["周血管/内皮缺氧与血管重塑", "2", "GSE"],
        ["T细胞效应状态重排", "4", "GSE、xenium_breast"],
        ["方向未解析的肺泡-毛细血管内皮状态", "1", "GSE193460"],
        ["肿瘤上皮缺氧-代谢-间质适应", "1", "GSE193460"],
        ["黑色素瘤IFN、固醇代谢与应激适应", "3", "GSE245582"],
        ["乳腺/肺上皮分化、修复与状态重塑", "4", "xenium_breast、xenium_lung"],
        ["黑色素瘤基质及髓系界面重塑", "2", "xenium_melanoma"],
        ["胰腺导管-免疫生态位及上皮修复", "3", "xenium_pancreatic"],
        ["合计", "20", "7 个数据集"],
    ]
    for r, values in enumerate(process_table):
        for c, value in enumerate(values):
            set_cell_text(doc.tables[27].cell(r, c), value)

    h = next(i for i, p in enumerate(doc.paragraphs) if p.text.strip() == "跨数据集轨迹过程综合比较")
    doc.paragraphs[h + 1].text = (
        "主要结论：节点级分析把原来仅基于component整体富集的候选标签，细化为可核查的近锚点—中段—远端状态变化。"
        "20条结构覆盖免疫效应重排、肿瘤代谢/应激适应、组织特异性上皮修复与分化、血管-基质重塑及多compartment生态位。"
    )
    doc.paragraphs[h + 2].text = (
        "平行结构：GSE与breast中的T细胞变化、GSE245582中的三条黑色素瘤适应结构，以及lung和pancreatic中的多条上皮结构，"
        "可具有相似功能主题但呈现不同基因顺序、空间背景或组成变化。功能标签相近不是删除或合并正式components的依据。"
    )
    doc.paragraphs[h + 3].text = (
        "数量边界：冻结 A0 含447个带边的root-specific components；本报告只解释每个root最大U-mass的20条代表结构。"
        "未进入边森林的孤立membership节点不在447中。root数、component数、代表性结构数和可命名生物学过程数均不能直接等同于真实trajectory数量。"
    )

    validation_heading = next(
        paragraph
        for paragraph in doc.paragraphs
        if paragraph.text.strip() == "验证状态与仍需外部验证的内容"
    )
    validation_heading.text = "验证状态与仍需外部验证的内容"
    validation_table = [
        ["验证维度", "本报告状态与解释边界"],
        ["节点/分段表达", "已完成：由原始h5ad精确聚合到正式metacell，并报告近锚点、中段和远端程序/基因变化。"],
        ["方向与拓扑", "已完成冻结 A0 方向审计：exact anchors固定，45,034条内部边不变；not_inferred边保留。方向不是实验时间或谱系证据。"],
        ["组成与混杂", "已完成：核查compartment、样本、模型、时间点及扰动构成；GSE193460-B和GSE245582明确标注条件混杂。"],
        ["身份与恶性验证", "仍需外部数据：全转录组scRNA-seq、扩展marker、组织参考label transfer、病理区域及CNV/恶性评分。"],
        ["因果与真实动态", "仍需实验：纵向采样、扰动、RNA velocity或谱系追踪；本报告不将候选方向升级为因果或真实时间。"],
    ]
    for r, values in enumerate(validation_table):
        for c, value in enumerate(values):
            set_cell_text(doc.tables[28].cell(r, c), value)

    conclusion_heading = next(
        paragraph
        for paragraph in doc.paragraphs
        if paragraph.text.strip() == "最终综合结论"
    )
    conclusion_heading.text = "最终综合结论"
    set_cell_text(
        doc.tables[29].cell(0, 0),
        "可用于论文的结论\n"
        "在7个空间转录组数据集中，NicheForest冻结 A0 的20条代表性component显示可重复出现但结构独立的生物状态组织："
        "T细胞记忆/细胞毒效应重排、肿瘤细胞缺氧/IFN/固醇代谢与应激适应、乳腺和肺上皮的分化/修复重塑、"
        "血管与成纤维细胞的基质适应，以及胰腺导管-免疫界面的多compartment过渡。"
        "节点级表达变化使每条结构都可由具体近锚点、中段和远端基因程序解释，并揭示了样本、扰动或模型构成对部分方向的影响。"
    )
    set_cell_text(
        doc.tables[30].cell(0, 0),
        "必要解释边界\n"
        "root仅用于exact structural anchoring；轨迹解释对象为整个representative component。"
        "约束方向层在固定拓扑上组织表达差异，不证明真实起点—终点、实验时间、谱系转换或因果机制。"
        "GSE193460-A无可定向边；pancreatic三条结构方向覆盖较低；GSE193460-B和GSE245582存在明显条件混杂。"
        "多compartment结构描述空间生态位而非单细胞转分化；内部tumor_epithelial名称在缺少病理、CNV或外部参考时不作为恶性身份的独立证据。"
    )

    replace_text_everywhere(
        doc,
        [
            ("v7.4.7", "v7.8.1"),
            ("relation-aware MST", "frozen A0 component MST"),
            ("relation-aware 结构", "冻结 A0 结构"),
            ("候选方向覆盖", "可定向边覆盖"),
            ("exact-anchor-constrained 候选方向", "exact-anchor-constrained 方向层"),
            ("exact-anchor 候选方向", "exact-anchor 约束方向层"),
            ("候选方向", "约束方向层"),
        ],
    )

    doc.add_heading("冻结跨树关系层：独立结果与生物学解释边界", level=1)
    doc.add_paragraph(
        "v7.8.1 的关系层与 A0 轨迹层分开冻结。exact mapping、留出预测、完整候选家族多重校正和网络去冗余后，"
        "共有 7 条独立支持的机制中性跨树关系：1 条 collision-like 空间汇聚和 6 条 promotion-like "
        "预测性分支响应关联；inhibition-like 为 0。这里的“collision-like”不等同于真实物理碰撞，"
        "“promotion-like”不等同于分子促进或因果调控；正式机制特异标签仍为 0。"
    )
    relation_rows = [
        ["数据集", "正式跨树关系", "轨迹层生物学解释", "论文边界"],
        ["GSE", "C47–C29：collision-like spatial convergence", "T细胞状态结构与内皮/血管重塑结构在空间中形成独立支持的汇聚关联。", "只能称空间汇聚；不称物理碰撞或细胞直接作用。"],
        ["GSE245582", "C41→C08：promotion-like directed predictive branch response", "C41状态对C08分支分配具有独立留出预测信息；CAF、COL5A1–SDC3仅为探索性注释。", "可称定向预测性分支响应关联；不称CAF介导的分子促进。"],
        ["xenium_melanoma", "C03→C15；C15→C03：双向独立 promotion-like", "髓系互作状态与活化基质成纤维状态之间存在双向、条件独立的分支响应关联。", "可称reciprocal association；不称正反馈环或双向激活。"],
        ["xenium_breast", "C00→C13；C00→C21；C21→C13：三条独立 promotion-like", "上皮与两条免疫/状态结构之间形成三条经网络去冗余后仍保留的分支响应关联。", "不称EMT调控链，也不把探索性CAF配体-受体注释升级为机制。"],
        ["GSE193460 / xenium_lung / xenium_pancreatic", "无正式支持关系", "当前数据与预设验证标准下未获得独立支持的泛型跨树关系。", "零结果不代表生物系统中不存在相互作用或抑制。"],
        ["GSE245582 审计项", "C41→C00：latent_shared_source_context", "控制共享source context后无独立预测增益，故从正式耦合图降级。", "不计入7条关系，不应用branch prior，不在正式关系图中绘制。"],
    ]
    relation_table = doc.add_table(rows=len(relation_rows), cols=4)
    relation_table.style = "Table Grid"
    for row_index, values in enumerate(relation_rows):
        for column_index, value in enumerate(values):
            set_cell_text(relation_table.cell(row_index, column_index), value)
    doc.add_paragraph(
        "关系层的 operational branch prior 仅改变受体分支的模型分配权重，不是实验测得的真实命运概率；"
        "collision-like 关系只作为 typed cross-tree edge，不更新 branch prior。"
    )

    doc.add_heading("七个数据集的正式关系计数", level=2)
    count_rows = [
        ["数据集", "collision-like", "promotion-like", "inhibition-like", "正式结论"],
        ["GSE", "1", "0", "0", "C47–C29 空间汇聚"],
        ["GSE193460", "0", "0", "0", "正式零结果"],
        ["GSE245582", "0", "1", "0", "C41→C08 分支响应"],
        ["xenium_breast", "0", "3", "0", "C00→C13、C00→C21、C21→C13"],
        ["xenium_lung", "0", "0", "0", "正式零结果"],
        ["xenium_melanoma", "0", "2", "0", "C03→C15、C15→C03"],
        ["xenium_pancreatic", "0", "0", "0", "正式零结果"],
    ]
    count_table = doc.add_table(rows=len(count_rows), cols=5)
    count_table.style = "Table Grid"
    for row_index, values in enumerate(count_rows):
        for column_index, value in enumerate(values):
            set_cell_text(count_table.cell(row_index, column_index), value)

    if not RELATION_BIOLOGY_TABLE.exists():
        raise FileNotFoundError(RELATION_BIOLOGY_TABLE)
    with RELATION_BIOLOGY_TABLE.open("r", encoding="utf-8-sig", newline="") as handle:
        relation_biology_rows = list(csv.DictReader(handle))

    doc.add_heading("七条正式关系的逐条生物学过程解释", level=2)
    doc.add_paragraph(
        "以下解释把关系两端各自已经冻结的代表轨迹过程与关系层证据合并陈述。"
        "关系类型是模型支持的机制中性结构，不把探索性配体-受体注释升级为正式机制。"
    )
    for row in relation_biology_rows:
        if row["formal_status"] != "supported_independent":
            continue
        relation_name = (
            "collision-like 空间汇聚"
            if row["relation_type"] == "collision_like"
            else "promotion-like 定向预测性分支响应关联"
        )
        doc.add_heading(
            f"{row['dataset']}｜{row['relation_id']}｜{relation_name}",
            level=3,
        )
        paragraph = doc.add_paragraph()
        paragraph.add_run("源轨迹过程：").bold = True
        paragraph.add_run(row["source_trajectory_process"])
        paragraph = doc.add_paragraph()
        paragraph.add_run("受体/另一端轨迹过程：").bold = True
        paragraph.add_run(row["receiver_trajectory_process"])
        paragraph = doc.add_paragraph()
        paragraph.add_run("综合生物学解释：").bold = True
        paragraph.add_run(row["integrated_biological_interpretation"])
        paragraph = doc.add_paragraph()
        paragraph.add_run("证据与论文边界：").bold = True
        paragraph.add_run(row["formal_evidence_and_boundary"])

    doc.add_heading("无正式支持关系的数据集与降级关系", level=2)
    for row in relation_biology_rows:
        if row["formal_status"] == "formal_zero_result":
            doc.add_heading(f"{row['dataset']}｜正式零结果", level=3)
            doc.add_paragraph(row["integrated_biological_interpretation"])
            doc.add_paragraph(row["formal_evidence_and_boundary"])
        elif row["formal_status"] == "downgraded_not_formal":
            doc.add_heading(
                f"{row['dataset']}｜{row['relation_id']}｜降级为共享背景",
                level=3,
            )
            doc.add_paragraph(row["integrated_biological_interpretation"])
            doc.add_paragraph(row["formal_evidence_and_boundary"])

    for dataset in ["GSE", "GSE245582", "xenium_breast", "xenium_melanoma"]:
        image = (
            RELATION_FIGURE_ROOT
            / dataset
            / "tree_tree_interaction_event_overview_v12.png"
        )
        if not image.exists():
            raise FileNotFoundError(image)
        doc.add_heading(f"{dataset}：冻结关系层可视化", level=2)
        paragraph = doc.add_paragraph()
        prepared = prepare_embedded_figure(image)
        paragraph.add_run().add_picture(str(prepared), width=Inches(6.35))
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_paragraph(
            "左侧为按原聚类着色的最终代表性轨迹与全部正式关系；右侧为存在的关系类型代表性局部放大。"
            "未支持的关系类型保留为明确零结果面板，不以低置信候选补位。"
        )

    doc.add_heading("外部文献支持与论文级证据边界", level=1)
    doc.add_paragraph(
        "本节文献用于检验轨迹标签是否符合已知生物学，并不参与root、component、方向或跨树关系的推断。"
        "“强支持”表示同一数据集原始研究或直接实验支持相应背景过程；“部分支持”表示相关组织、细胞状态或机制具有直接证据，"
        "但不能验证本研究的精确cluster ID、结构方向或跨树边；“背景支持”只说明解释在领域知识上合理。"
        "任何外部文献都不能替代本项目的exact mapping、冻结A0拓扑与内部表达证据。文献核验日期：2026-08-01。"
    )
    literature_rows = [
        {
            "report_target": "GSE193460",
            "support_level": "强支持（数据集背景）",
            "supported_claim": "Perturb-map肺癌模型及Tgfbr2缺失相关的纤维黏液样TME和T细胞排斥。",
            "unsupported_claim": "不验证C17/C18的精确方向，也不把其他KO混杂解释为自然肿瘤时间。",
            "references": "[1]",
        },
        {
            "report_target": "GSE245582 A-C",
            "support_level": "强支持（数据集背景）；轨迹细节为内部证据",
            "supported_claim": "靶向治疗过程中存在持留/耐药状态、空间异质性和代谢优先级变化。",
            "unsupported_claim": "不验证三条结构轴的严格时间先后或单一IFN诱导链。",
            "references": "[2]",
        },
        {
            "report_target": "xenium_lung A-C",
            "support_level": "部分支持",
            "supported_claim": "损伤后肺上皮可出现共同过渡/修复状态并连接肺泡再生。",
            "unsupported_claim": "不证明CFTR/ELF5介导，也不确认AT1、AT2、club、basal或恶性亚型。",
            "references": "[3]",
        },
        {
            "report_target": "xenium_breast A",
            "support_level": "背景支持",
            "supported_claim": "FOXA1/GATA3相关腔面身份和乳腺上皮状态异质性。",
            "unsupported_claim": "CLDN4/CEACAM6/KLF5高表达不能单独定义为更高分化或确定恶性亚型。",
            "references": "[4]",
        },
        {
            "report_target": "xenium_breast B-C及breast关系层",
            "support_level": "部分支持",
            "supported_claim": "乳腺癌中T细胞存在空间分区和上皮内克隆扩增，支持免疫-上皮生态位解释。",
            "unsupported_claim": "不验证IL7R/CCR7到细胞毒状态的精确方向，也不证明T细胞驱动上皮重塑。",
            "references": "[5]",
        },
        {
            "report_target": "xenium_melanoma A及双向关系",
            "support_level": "部分支持",
            "supported_claim": "黑色素瘤CAF可呈活化/炎症程序，并与髓系微环境耦合。",
            "unsupported_claim": "不证明C03与C15构成双向激活、反馈环或确定的分子调控机制。",
            "references": "[6]",
        },
        {
            "report_target": "xenium_melanoma B",
            "support_level": "强支持（过程合理性）",
            "supported_claim": "黑色素瘤来源melanosome可经角质形成细胞/成纤维细胞传递并被巨噬细胞摄取，改变巨噬细胞状态。",
            "unsupported_claim": "不证明髓系细胞发生谱系转换，也不直接验证本研究component方向。",
            "references": "[7]",
        },
        {
            "report_target": "xenium_pancreatic A-B",
            "support_level": "背景/部分支持",
            "supported_claim": "胰腺癌具有显著空间TME异质性，导管、免疫、基质和内分泌信号可形成邻近或混合区域。",
            "unsupported_claim": "不证明导管-内分泌转分化，也不证明导管区域因果募集T细胞。",
            "references": "[8,9]",
        },
        {
            "report_target": "xenium_pancreatic C",
            "support_level": "部分支持",
            "supported_claim": "TFF1/TFF2及胰管腺相关程序参与炎症损伤后的胰管上皮修复。",
            "unsupported_claim": "不验证本研究DMBT1/TFF2到LAMB3/MET状态轴的精确顺序。",
            "references": "[10]",
        },
        {
            "report_target": "GSE C47-C29 collision-like",
            "support_level": "跨癌种背景支持",
            "supported_claim": "炎症性静脉内皮生态位可与淋巴细胞跨内皮迁移和免疫空间组织相关。",
            "unsupported_claim": "引用来自乳腺癌，只能作为免疫-血管界面类比，不能验证GSE精确边。",
            "references": "[11]",
        },
        {
            "report_target": "全部7条跨树关系",
            "support_level": "模型支持；无正式机制标签",
            "supported_claim": "exact-mapping、留出预测、多重校正和网络去冗余支持其作为泛型跨树关系。",
            "unsupported_claim": "外部文献不能证明具体cluster-ID边、物理碰撞、分子促进、反馈环或因果回路。",
            "references": "内部审计",
        },
    ]
    literature_table = doc.add_table(rows=len(literature_rows) + 1, cols=5)
    literature_table.style = "Table Grid"
    literature_headers = ["报告对象", "支持等级", "文献可支持内容", "不能据此主张", "引用"]
    for column_index, value in enumerate(literature_headers):
        set_cell_text(literature_table.cell(0, column_index), value)
    keep_table_row_together(literature_table.rows[0], repeat_as_header=True)
    for row_index, row in enumerate(literature_rows, start=1):
        values = [
            row["report_target"],
            row["support_level"],
            row["supported_claim"],
            row["unsupported_claim"],
            row["references"],
        ]
        for column_index, value in enumerate(values):
            set_cell_text(literature_table.cell(row_index, column_index), value)
        keep_table_row_together(literature_table.rows[row_index])

    audit_csv = REPORT_DIR / "BIOLOGICAL_INTERPRETATION_LITERATURE_EVIDENCE_AUDIT.csv"
    with audit_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(literature_rows[0]))
        writer.writeheader()
        writer.writerows(literature_rows)

    doc.add_heading("参考文献", level=2)
    references = [
        "[1] Dhainaut M, et al. Spatial CRISPR genomics identifies regulators of the tumor microenvironment. Cell. 2022;185:1223-1239.e20. doi:10.1016/j.cell.2022.02.015.",
        "[2] Rubinstein JC, et al. Spatiotemporal Profiling Defines Persistence and Resistance Dynamics During Targeted Treatment of Melanoma. Cancer Res. 2025;85:987-1002. doi:10.1158/0008-5472.CAN-24-0690.",
        "[3] Strunz M, et al. Alveolar regeneration through a Krt8+ transitional stem cell state that persists in human lung fibrosis. Nat Commun. 2020;11:3559. doi:10.1038/s41467-020-17358-3.",
        "[4] Bach K, et al. A single-cell RNA expression atlas of normal, preneoplastic and tumorigenic states in the human breast. EMBO J. 2021;40:e107333. doi:10.15252/embj.2020107333.",
        "[5] Romanens L, et al. Clonal expansion of intra-epithelial T cells in breast cancer revealed by spatial transcriptomics. Int J Cancer. 2023;153:1568-1578. doi:10.1002/ijc.34620.",
        "[6] Filipescu D, et al. MacroH2A restricts inflammatory gene expression in melanoma cancer-associated fibroblasts by coordinating chromatin looping. Nat Cell Biol. 2023;25:1332-1345. doi:10.1038/s41556-023-01208-7.",
        "[7] Parikh R, et al. Recycled melanoma-secreted melanosomes regulate tumor-associated macrophage diversification. EMBO J. 2024;43:3553-3586. doi:10.1038/s44318-024-00103-7.",
        "[8] Khaliq AM, et al. Spatial transcriptomic analysis of primary and metastatic pancreatic cancers highlights tumor microenvironmental heterogeneity. Nat Genet. 2024;56:2455-2465. doi:10.1038/s41588-024-01914-4.",
        "[9] Ren Z, et al. Spatial transcriptomics reveals the heterogeneity and FGG+CRP+ inflammatory cancer-associated fibroblasts replace islets in pancreatic ductal adenocarcinoma. Front Oncol. 2023;13:1112576. doi:10.3389/fonc.2023.1112576.",
        "[10] Yamaguchi J, et al. Pancreatic duct glands are a progenitor compartment responsible for pancreatic ductal epithelial repair. Stem Cell Res. 2015;15:190-202. doi:10.1016/j.scr.2015.05.006.",
        "[11] Wang X, et al. Spatially resolved atlas of breast cancer uncovers intercellular machinery of venular niche governing lymphocyte extravasation. Nat Commun. 2025;16:3348. doi:10.1038/s41467-025-58511-0.",
    ]
    for reference in references:
        paragraph = doc.add_paragraph(reference)
        paragraph.paragraph_format.space_after = Pt(2)
        paragraph.paragraph_format.line_spacing = 1.0
        for run in paragraph.runs:
            run.font.size = Pt(9)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(f"[FINAL] REPORT_BUILD_PASS {OUTPUT}")


if __name__ == "__main__":
    main()
