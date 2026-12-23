#!/usr/bin/env python3
"""Build the current frozen breast trajectory biological interpretation DOCX."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image


BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
PALE_BLUE = "E8EEF5"
PALE_GREEN = "E7F2EC"
PALE_ORANGE = "FFF2DE"
PALE_RED = "FBE8E8"
INK = "20252A"
MUTED = "64727E"
WHITE = "FFFFFF"
ROOT_COLORS = {"R0": "#C84555", "R1": "#2F78BD", "R2": "#22945F"}
DXA_TOTAL = 9360


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths: list[int]) -> None:
    if sum(widths) != DXA_TOTAL:
        raise ValueError(f"Table widths must sum to {DXA_TOTAL}, got {sum(widths)}")
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(DXA_TOTAL))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), "120")
    tbl_ind.set(qn("w:type"), "dxa")
    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)
    for row in table.rows:
        tr_pr = row._tr.get_or_add_trPr()
        if tr_pr.find(qn("w:cantSplit")) is None:
            tr_pr.append(OxmlElement("w:cantSplit"))
        for cell, width in zip(row.cells, widths):
            cell.width = Inches(width / 1440)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell)
            tc_w = cell._tc.get_or_add_tcPr().find(qn("w:tcW"))
            tc_w.set(qn("w:w"), str(width))
            tc_w.set(qn("w:type"), "dxa")


def set_run_font(run, size=11, bold=False, color=INK, italic=False) -> None:
    run.font.name = "Calibri"
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = RGBColor.from_string(color)


def add_para(doc, text: str, *, size=11, bold=False, color=INK, after=6,
             align=WD_ALIGN_PARAGRAPH.LEFT, italic=False, keep=False):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.keep_with_next = keep
    set_run_font(p.add_run(text), size=size, bold=bold, color=color, italic=italic)
    return p


def add_callout(doc, label: str, text: str, fill=PALE_BLUE) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    set_table_geometry(table, [DXA_TOTAL])
    cell = table.cell(0, 0)
    set_cell_shading(cell, fill)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.keep_together = True
    set_run_font(p.add_run(label + "  "), size=10.5, bold=True, color=DARK_BLUE)
    set_run_font(p.add_run(text), size=10.5, color=INK)
    add_para(doc, "", after=2)


def add_heading(doc, text: str, level: int = 1) -> None:
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.keep_with_next = True
    set_run_font(p.add_run(text), size={1: 16, 2: 13, 3: 12}[level], bold=True,
                 color=BLUE if level < 3 else DARK_BLUE)


def add_table(doc, headers: list[str], rows: list[list[str]], widths: list[int],
              font_size=9.2) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for idx, text in enumerate(headers):
        set_cell_shading(hdr[idx], PALE_BLUE)
        p = hdr[idx].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        set_run_font(p.add_run(text), size=font_size, bold=True, color=DARK_BLUE)
    for values in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(values):
            p = cells[idx].paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.1
            if idx > 0 and len(value) < 18:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_run_font(p.add_run(str(value)), size=font_size, color=INK)
    set_table_geometry(table, widths)
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    add_para(doc, "", after=2)


def add_figure(doc, path: Path, caption: str, width=6.35) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    p.add_run().add_picture(str(path), width=Inches(width))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(0)
    cap.paragraph_format.space_after = Pt(8)
    cap.paragraph_format.keep_with_next = True
    set_run_font(cap.add_run(caption), size=9, color=MUTED, italic=True)


def crop_final_trajectory_panel(source: Path, output: Path) -> Path:
    image = Image.open(source)
    width, height = image.size
    # The current Figure 2 final-trajectory band occupies the lower ~19%.
    crop = image.crop((0, int(height * 0.805), width, height))
    output.parent.mkdir(parents=True, exist_ok=True)
    crop.save(output)
    return output


def format_num(value, digits=3) -> str:
    return f"{float(value):.{digits}f}"


def make_evidence_figure(p8: Path, output: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = pd.read_csv(p8 / "P8_ROOT_IDENTITY_AUDIT.csv")
    branch = pd.read_csv(p8 / "P8_BRANCH_IDENTITY_AUDIT.csv")
    prog = pd.read_csv(p8 / "P8_CONTINUOUS_PSEUDOTIME_FUNCTIONS.csv")
    share = pd.read_csv(p8 / "P8_SOFT_SHARING_SUMMARY.csv")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.0), dpi=220)
    fig.subplots_adjust(hspace=0.48, wspace=0.36, left=0.09, right=0.97, top=0.95, bottom=0.10)

    ax = axes[0, 0]
    labels = root.root_a + "-" + root.root_b
    y = np.arange(len(root))[::-1]
    vals = root.standardized_centroid_distance.to_numpy(float)
    colors = [ROOT_COLORS["R1"] if v >= 0.5 else "#8D98A3" for v in vals]
    ax.hlines(y, 0, vals, color=colors, lw=2)
    ax.scatter(vals, y, c=colors, s=45, zorder=3)
    ax.axvline(0.5, color="#DE7C20", ls="--", lw=1)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("standardized root-profile distance")
    ax.set_title("A  Root-profile distinction", loc="left")
    ax.grid(axis="x", color="#E4E8EB", lw=0.6)

    ax = axes[0, 1]
    y = np.arange(len(branch))[::-1]
    effects = branch.best_effect.to_numpy(float)
    colors = [ROOT_COLORS[x] for x in branch.root_id]
    ax.axvline(0, color="#9AA3AA", lw=0.8)
    ax.hlines(y, 0, effects, color=colors, lw=2)
    ax.scatter(effects, y, c=colors, s=42, zorder=3)
    ax.set_yticks(y, branch.branch_id)
    ax.set_xlabel("best specialization effect")
    ax.set_title("B  Frozen branch specialization", loc="left")
    ax.grid(axis="x", color="#E4E8EB", lw=0.6)

    selected = [
        "external_curated::B_CELL", "external_curated::NAIVE_MEMORY_T",
        "Hallmark_2020::G2-M Checkpoint", "Hallmark_2020::Hypoxia",
        "Hallmark_2020::mTORC1 Signaling", "Hallmark_2020::Protein Secretion",
        "Hallmark_2020::Complement", "Hallmark_2020::UV Response Dn",
    ]
    short = ["B cell", "Naive/memory T", "G2-M", "Hypoxia", "mTORC1", "Protein secretion", "Complement", "UV response Dn"]
    branches = branch.branch_id.tolist()
    matrix = np.full((len(branches), len(selected)), np.nan)
    for i, bid in enumerate(branches):
        part = prog[(prog.branch_id == bid) & (prog.qualifying_progression.astype(bool))].set_index("score_id")
        for j, score in enumerate(selected):
            if score in part.index:
                matrix[i, j] = float(part.loc[score, "spearman_rho"])
    ax = axes[1, 0]
    masked = np.ma.masked_invalid(matrix)
    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad("#F0F2F4")
    im = ax.imshow(masked, aspect="auto", vmin=-0.9, vmax=0.9, cmap=cmap)
    ax.set_yticks(range(len(branches)), branches)
    ax.set_xticks(range(len(short)), short, rotation=35, ha="right")
    ax.set_title("C  Qualifying continuous progression", loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("Spearman rho")

    ax = axes[1, 1]
    groups = ["root_specific", "soft_shared_only", "structurally_multi_tree"]
    labels = ["Root-specific", "Soft-shared", "Multi-tree"]
    x = np.arange(3)
    subtype = [float(share.set_index("sharing_group").loc[g, "subtype_entropy_mean"]) for g in groups]
    boundary = [float(share.set_index("sharing_group").loc[g, "boundary_fraction"]) for g in groups]
    ax.plot(x, subtype, marker="o", lw=1.8, color="#2F78BD", label="subtype entropy")
    ax.plot(x, boundary, marker="s", lw=1.8, color="#DE7C20", label="boundary fraction")
    ax.set_xticks(x, labels, rotation=15)
    ax.set_ylim(0.65, 1.02)
    ax.set_title("D  Soft-sharing context", loc="left")
    ax.grid(axis="y", color="#E4E8EB", lw=0.6)
    ax.legend(frameon=False, loc="lower right")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)
    return output


def setup_document() -> Document:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.35)
    section.footer_distance = Inches(0.35)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25
    for level, size, color, before, after in [(1, 16, BLUE, 18, 10), (2, 13, BLUE, 14, 7), (3, 12, DARK_BLUE, 10, 5)]:
        style = doc.styles[f"Heading {level}"]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.LEFT
    set_run_font(header.add_run("NicheForest | Current frozen breast T0"), size=8.5, bold=True, color=MUTED)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_run_font(footer.add_run("Current frozen interpretation  |  "), size=8.5, color=MUTED)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    footer._p.append(fld)
    return doc


def build_doc(root: Path) -> Path:
    p6 = root / "outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast"
    p8 = root / "outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation"
    p9 = root / "outputs/NicheForest_paper_frozen_candidate/P9_multitree_vs_singletree"
    out = p8 / "完整轨迹生物学过程解释_当前冻结T0版.docx"
    evidence = root / "outputs/CB_figure/paper_main_composites_same_style_final/Figure4_additional_frozen_validation_same_style.png"
    trajectory_full = root / "outputs/CB_figure/paper_main_composites_same_style_final/Figure2_current_results_same_style_correct_order.png"
    trajectory_figure = crop_final_trajectory_panel(
        trajectory_full, p8 / "P8_CURRENT_FINAL_TRAJECTORIES.png"
    )

    branch = pd.read_csv(p8 / "P8_BRANCH_IDENTITY_AUDIT.csv")
    root_audit = pd.read_csv(p8 / "P8_ROOT_IDENTITY_AUDIT.csv")
    prog = pd.read_csv(p8 / "P8_CONTINUOUS_PSEUDOTIME_FUNCTIONS.csv")
    comp = pd.read_csv(p6 / "P6_T0_BRANCH_COMPOSITION.csv")
    share = pd.read_csv(p8 / "P8_SOFT_SHARING_SUMMARY.csv")
    p9_effect = pd.read_csv(p9 / "P9_BIOLOGICAL_EFFECT_SIZES.csv")

    doc = setup_document()
    add_para(doc, "NICHEFOREST BIOLOGICAL INTERPRETATION", size=10, bold=True, color=MUTED, after=8)
    add_para(doc, "当前冻结 breast 多 root 轨迹的生物学过程解释", size=23, bold=True, color=INK, after=4)
    add_para(doc, "Xenium breast | P6 frozen rerun + P8 biological validation + P9 control", size=13,
             color=MUTED, after=14)
    add_table(doc, ["版本字段", "当前定义"], [
        ["主轨迹对象", "冻结 branch-scale T0；Tfinal = T0"],
        ["轨迹规模", "883 metacell；3 roots；7 branches；974 fine edges"],
        ["正式 relation", "6 个有向 root pair 被检验；0 个正式调用；无 relation-conditioned rewiring"],
        ["粗粒度组成", "7/7 分支均为 lymphoid 主导"],
        ["生成日期", str(date.today())],
    ], [2700, 6660], font_size=9.6)
    add_callout(doc, "版本替代说明", "本文件替代旧 v7.8.1 文档中的 breast 章节。旧章节所写的上皮轨迹及 C00->C13、C00->C21、C21->C13 等正式跨树关系，不适用于当前冻结结果。", PALE_ORANGE)
    add_callout(doc, "核心结论", "当前结果支持三个 root 条件下的七条 lymphoid 程序轨迹及其分支内有序变化；不支持 breast 数据中的正式跨树关系、因果作用、真实谱系或真实拓扑准确性。", PALE_GREEN)

    add_heading(doc, "1. 当前轨迹对象与证据边界", 1)
    add_para(doc, "当前论文主分析对象是冻结的 T0，而不是经过跨树关系改写后的树。CMI-E 与 relation detector 在 T0 和 tau0 之后运行，但 breast 中没有任何 pair 通过完整 gate，因此 refinement 自动 abstain，最终 Tfinal 与 T0 完全相同。")
    add_para(doc, "所有 root、branch、step 和 tau0 都在生物学打分前冻结。主要验证使用 external curated 与 Hallmark 定义，并在下游打分中移除 50 个直接用于 branch assignment 的 HVG；Reactome 与 GO BP 只作为次级解释。由于 candidate PCA 仍使用了完整 panel，这不是完全独立的外部实验验证。")
    add_callout(doc, "术语纪律", "本文中的 trajectory 表示 root-conditioned expression/spatial progression representation，不等同于细胞谱系；Hallmark 名称表示统计程序标签，不自动等同于对应激素、组织或机制的直接激活。", PALE_BLUE)

    add_heading(doc, "2. 当前建树结果", 1)
    add_figure(doc, trajectory_figure, "图 1  当前冻结 breast 的候选与最终代表性轨迹。显示层包含 334 条确定性中密度合法边；完整 T0/Tfinal 保留 974 条 fine edges。")
    add_table(doc, ["Root", "Branch", "Metacells", "Represented cells", "Coarse compartment"], [
        [r.root_id, r.branch_id, str(int(r.n_metacells)), str(int(r.represented_cells)), str(r.top_compartment)]
        for r in comp.itertuples(index=False)
    ], [900, 1300, 1300, 1900, 3960], font_size=8.8)
    add_para(doc, "表中 7 条分支均为 lymphoid 主导，因此当前文档不再保留旧版对 breast epithelial trajectory 的解释。R2 的两个分支规模较小，所有强效应均需结合样本量与 bootstrap 区间谨慎解读。", size=10.2, color=MUTED)

    add_heading(doc, "3. 生物学验证总览", 1)
    add_figure(doc, evidence, "图 2  当前冻结轨迹的独立/半独立生物学证据：root profile、分支专化、连续 pseudotime 程序及 soft-sharing context。")
    add_table(doc, ["验证项目", "结果", "判定"], [
        ["Root-profile distinction", "2/3 pair 通过预注册 effect-size + spatial permutation gate", "PASS"],
        ["Branch specialization", "7/7 branches 通过；每支至少 15 个 primary score 达标", "PASS"],
        ["Ordered progression", "7/7 branches 至少一个连续 score 达标", "PASS"],
        ["Leave-construction-HVG-out", "70/73 qualifying effects 保留，95.9%", "PASS"],
        ["Cross-tree relation", "0/6 ordered pair 被正式调用", "ABSTAIN"],
    ], [2700, 5000, 1660], font_size=9.1)

    add_heading(doc, "4. Root 层级解释", 1)
    add_heading(doc, "R0 与 R1：部分分离，而非完全独立身份", 2)
    r01 = root_audit[(root_audit.root_a == "R0") & (root_audit.root_b == "R1")].iloc[0]
    add_para(doc, f"R0-R1 的标准化 profile 距离为 {format_num(r01.standardized_centroid_distance)}，空间 block permutation q={format_num(r01.spatial_block_permutation_q)}。统计上可区分，但没有达到预注册 effect-size gate，因此只能表述为部分分离，不能把 R0 与 R1 命名成两个已经确定的细胞亚型。")
    add_heading(doc, "R2：相对更独立的 root-conditioned 程序", 2)
    r02 = root_audit[(root_audit.root_a == "R0") & (root_audit.root_b == "R2")].iloc[0]
    r12 = root_audit[(root_audit.root_a == "R1") & (root_audit.root_b == "R2")].iloc[0]
    add_para(doc, f"R0-R2 与 R1-R2 的标准化距离分别为 {format_num(r02.standardized_centroid_distance)} 和 {format_num(r12.standardized_centroid_distance)}，二者 q 均为 0.002，且通过预注册 gate。该结果支持 R2 携带较独立的 lymphoid 程序背景，但仍不授权具体 T/B 亚型命名。")

    add_heading(doc, "5. 七条分支的过程解释", 1)
    branch_notes = {
        "R0_b0": "该分支相对 R0_b1 富集 B-cell-associated score。沿 tau0，G2-M checkpoint 明显下降；IL-6/JAK/STAT3 与 B-cell score 呈较弱上升。最稳妥的解释是增殖程序减弱，并伴随适度的炎症/淋巴程序重排，而不是已经证明的 B 细胞分化。",
        "R0_b1": "该分支相对缺乏 B-cell-associated score。沿 tau0，naive/memory-T score 下降，而 mitotic-spindle 与 androgen-response 标签上升。这里的 androgen response 仅是 Hallmark 程序名；整体更适合描述为由 naive/memory-like 特征向增殖/应激相关状态偏移。",
        "R1_b0": "跨分支比较中该分支相对 hypoxia-low，但分支内部随 tau0 的 hypoxia、mTORC1、protein secretion、coagulation 与多种代谢/结构程序同步上升。二者并不矛盾：前者是 sibling 间基线差异，后者是本分支内的有序变化。可概括为广泛的代谢、缺氧与分泌相关程序增强。",
        "R1_b1": "该分支相对富集 UV-response-down 标签；沿 tau0，mTORC1、early/late estrogen-response 和 IL-6/JAK/STAT3 score 增加。可描述为应激背景下的代谢与炎症信号增强，不能直接解释为激素驱动机制。",
        "R1_b2": "该分支的最强专化驱动是 G2-M checkpoint。沿 tau0，androgen-response、protein-secretion 与 allograft-rejection score 上升，支持 cell-cycle-rich 分支伴随分泌和免疫活化程序变化。",
        "R2_b0": "该分支相对 R2_b1 显著 complement-low，但沿 tau0 出现广泛正向程序，包括 mTORC1、hypoxia、coagulation、mitotic spindle 与 protein secretion。由于仅有 25 个 metacell，部分强相关的 bootstrap 区间较宽；最合理定位是小规模、广泛激活的 complement-low progression。",
        "R2_b1": "该分支相对 R2_b0 显著 complement-high。沿 tau0，UV-response-down、apoptosis 与 cholesterol-homeostasis score 下降，而 B-cell-associated score 上升。由于仅有 26 个 metacell，该分支应作为有序程序候选而非确定亚型或谱系。",
    }
    branch_rows = []
    for row in branch.itertuples(index=False):
        part = prog[(prog.branch_id == row.branch_id) & (prog.qualifying_progression.astype(bool))].copy()
        part["abs_rho"] = part.spearman_rho.abs()
        top = part.sort_values("abs_rho", ascending=False).head(3)
        top_text = "; ".join(f"{x.score_id.split('::')[-1]} ({float(x.spearman_rho):+.2f})" for x in top.itertuples(index=False))
        branch_rows.append([row.branch_id, str(int(comp.loc[comp.branch_id == row.branch_id, "n_metacells"].iloc[0])),
                            row.best_score_id.split("::")[-1], f"{float(row.best_effect):+.2f}", top_text])
    add_table(doc, ["Branch", "n", "Best specialization", "Effect", "Top continuous rho"], branch_rows,
              [1100, 600, 2500, 900, 4260], font_size=8.1)
    for bid in branch.branch_id:
        add_heading(doc, bid, 2)
        add_para(doc, branch_notes[bid])

    add_heading(doc, "6. Soft assignment 与共享细胞", 1)
    add_para(doc, "Soft assignment 不是把共享细胞强行归到单一 root，而是保留边界和多 root 支持。当前 structurally multi-tree 组的 subtype entropy 与 boundary fraction 最高，支持共享细胞更常位于异质、边界化的上下文中。")
    add_table(doc, ["Sharing group", "Metacells", "Membership entropy", "Subtype entropy", "Boundary fraction"], [
        [r.sharing_group, str(int(r.n_metacells)), format_num(r.membership_entropy_mean),
         format_num(r.subtype_entropy_mean), format_num(r.boundary_fraction)]
        for r in share.itertuples(index=False)
    ], [2600, 1200, 1800, 1800, 1960], font_size=8.8)
    add_callout(doc, "不能写成什么", "空间 centroid-gap 并不支持简单的“共享细胞位于两个 root 几何中点”模型。因此可以写 boundary enrichment 和 annotation mixture，但不能写成已证明的物理过渡带。", PALE_ORANGE)

    add_heading(doc, "7. CMI-E 与跨树关系", 1)
    add_para(doc, "CMI-E 在当前流程中位于 T0/tau0 之后，是独立 evidence channel，不是最后建树步骤，也不是因果证明。breast 中 6 个有向 root pair 均完成 raw dependency、environment-adjusted dependency、environment drop/trust/conflict、multiscale significance 与 localization 审计，但没有任何 pair 通过完整 relation gate。")
    add_callout(doc, "当前 biological conclusion", "0 个正式 relation call 表示方法在当前 breast 切片上选择 abstention。它不能被解释为生物学上绝对不存在 cross-trajectory interaction，只表示现有数据与冻结阈值不足以支持正式关系或改树。", PALE_GREEN)

    add_heading(doc, "8. Multi-tree 对照的真实结论", 1)
    add_para(doc, "P9 使用同一 883 个 metacell 和同一 43 个 leave-construction-HVG-out score，将 multi-tree 与 native/complexity-matched global tree 比较。multi-tree 提高 program separation 与 program purity，但 functional continuity 下降，因此总体 hard gate 为 FAIL。")
    p9_rows = []
    for r in p9_effect.itertuples(index=False):
        label = "Complexity-matched" if "complexity" in r.comparison else "Native global"
        p9_rows.append([label, r.metric, format_num(r.multi_tree_score), format_num(r.control_score), f"{float(r.point_delta):+.3f}"])
    add_table(doc, ["Control", "Metric", "Multi-tree", "Control", "Delta"], p9_rows,
              [2100, 2700, 1500, 1500, 1560], font_size=8.8)
    add_para(doc, "因此论文可以主张 multi-root representation 带来更清晰的程序分离与纯度，但不能声称它在所有生物学指标上都优于单树；连续性存在明确代价。", size=10.4, bold=True, color=DARK_BLUE)

    add_heading(doc, "9. 论文可用表述", 1)
    add_table(doc, ["证据层级", "可用表述"], [
        ["SUPPORTED", "Frozen T0 identifies seven root-conditioned lymphoid branches with reproducible branch specialization and ordered within-branch program changes."],
        ["QUALIFIED", "Soft-shared and structurally multi-tree metacells show greater annotation mixture and boundary enrichment."],
        ["QUALIFIED", "The multi-tree representation improves program separation and purity relative to global-tree controls, with reduced functional continuity."],
        ["ABSTAIN", "No cross-tree relation passed the frozen breast gate; no relation-conditioned topology change was applied."],
        ["NOT SUPPORTED", "Causal interaction, true lineage, true topology recovery, authorized fine T-cell subtype identity, or population-level generalization."],
    ], [1900, 7460], font_size=9.0)

    add_heading(doc, "10. 局限性与使用说明", 1)
    for text in [
        "这是单个 breast spatial section 的结果，metacell 不能当作独立患者或生物学重复。",
        "候选 PCA 使用了完整 panel，因而 P8 不是严格意义上的独立 assay 验证；leave-construction-HVG-out 只减少直接自证循环。",
        "R2 两条分支规模较小，强效应需要结合 bootstrap 稳定性和后续切片复现。",
        "旧文档中其他数据集的生物学章节没有在本次 P6/P8 breast 冻结流程下重新计算，不应被当作当前 breast 证据。",
    ]:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.left_indent = Inches(0.375)
        p.paragraph_format.first_line_indent = Inches(-0.188)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.25
        set_run_font(p.add_run(text), size=11, color=INK)

    doc.core_properties.title = "当前冻结 breast 多 root 轨迹的生物学过程解释"
    doc.core_properties.subject = "NicheForest current frozen T0 biological interpretation"
    doc.core_properties.author = "NicheForest project"
    doc.core_properties.keywords = "NicheForest, breast, trajectory, T0, pseudotime, biological interpretation"
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    return out


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    print(build_doc(root))
