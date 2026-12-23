from common import *
def main():
 candidates=read(O/'reference_candidate_decisions.csv')
 (O/'REFERENCE_SELECTION_AUDIT.md').write_text('''# 外部参考选择与标签审计

选择规则在 `PROTOCOL_LOCK.json`、`EXTERNAL_SCORING_LOCK.md` 和 `CAF_CONTRAST_LOCK.md` 中先于新表达计分记录。优先同物种、乳腺、乳腺癌；必须核实表达、基因名、barcode-author-label 连接与 patient。CAF 横截面类别不作为真实时间。全部候选，无论可访问性和结果方向，见下表。

'''+candidates.to_markdown(index=False)+'''

## 真实来源与访问记录

- [GSE176078](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176078) 官方压缩包通过断点续传复制到本次目录；旧 42 MB partial 保留。Broad 官方 API 本次仍为401，记录于 REFERENCE_FETCH_LOG.json。GEO 包才是实际下载源，不假称从 Broad 获取成功。
- [原作者 Wu 等论文](https://doi.org/10.1038/s41588-021-00911-1) 的 CAF s1/s2、s3、s4/s5 为表达推断的状态，不是实验分化时间；Cancer Epithelial 需核对原作者 CNV-based taxonomy，不能使用所有 epithelial cells。
- [GSE195861](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE195861) 官方GEO补充列表仅 RAW.tar；历史P3表达为33,538 features×2,462 barcodes。作者论文入口403；出版补充图有类群图但本次未取得原作者可连接的恶性细胞barcode表。搜索涵盖GEO/SOFT、出版商/figshare、公开代码和第三方图谱。
- 新发现 [HTAN四队列图谱](https://zenodo.org/records/21539847) 的45 MB注释CSV已真实下载，350,031行、13列；Japan部分32,636行。**无barcode列、无原始行名**，不能与P3安全连接。`GSE195861_barcode_annotation_audit.csv` 记录完整schema；`GSE195861_third_party_annotation_counts.csv` 保留作者状态/病理计数。这是第三方集成注释，不是Tokura原标签。
- [Cords CAF分类](https://doi.org/10.1038/s41467-023-39762-1) 的临床和DE补充表已下载。包含真实scRNA对象的 [Zenodo记录](https://zenodo.org/records/7540604) 中ZIP约2.17 GB，本次未下载该对象，因此不虚构patient-level评分。
- [CAF/CAP参考](https://doi.org/10.1038/s41467-024-47068-z) 的公开RDS约205 MB是CAP对象；不将其未经核验改名为CAF。当前无Rscript、pyreadr/rdata和infercnvpy，未以自写简化CNV或marker gate冒充恶性识别。
- [INVADE公开数据](https://doi.org/10.6084/m9.figshare.21591351) 确有55份全组织bulk计数和临床metadata。核对Methods后确认**不是分选CAF**，只保留设计审计，没有作为CAF/恶性细胞真值计分。

所有下载URL、最终URL、时间、大小、SHA256见 JSON receipts；网络沙箱首轮DNS失败也保留，随后获准联网成功的状态另存，不把HTTP200验证码当有效GEO数据（实际样本审计使用FTP SOFT）。来源文件未取得/未解析时明确NOT_RUN，不填零分。
''',encoding='utf-8')
 (O/'SOURCE_TUMOUR_SUBTYPE_AUDIT.md').write_text('''# xe1 原始肿瘤分子亚型审计

## 核实结果

采用的xe1来自[Zenodo 10076046](https://zenodo.org/records/10076046) 的原始预印本Sample #1连续切片。前次审计已将xe1_cells.csv.gz的MD5与官方记录核对一致。本次不重复该检查，不增加患者复本。

[原作者正式论文 Methods / Samples and sample collection](https://doi.org/10.1038/s41467-023-43458-x) 与 [NCBI BioProject PRJNA1017494](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1017494) 一致记录：

|项目|核实事实|边界|
|---|---|---|
|标本|Sample #1；Discovery Life Sciences；FFPE乳腺肿瘤；2021-07-26采集|公开去标识标本，不杜撰公开patient ID或年龄|
|分期|T2N1M0 / Stage II-B|不是细胞伪时间|
|ER|阳性|临床受体状态|
|PR|阴性|不能用局部PGR RNA阳性改写整块临床状态|
|HER2|阳性|不等同于PAM50 HER2-enriched|
|PAM50|NOT_FOUND：所审查原文、元数据、补充材料及公开伴随代码未见该标本确定分型|不能据ER+/HER2+推定Luminal B|
|病理区域|原作者区分DCIS与invasive，DCIS内部存在不同分子区域|不是实验追踪的祖先-后代真值|

正式论文另有Sample #2（ER−/HER2+/PR−），不得将其属性套给xe1。原文还报道局部DCIS区域三受体RNA阳性，这体现区域异质性，不能用RNA区域直接重定临床IHC或PAM50。

## GSE59246亚型敏感性：完整保留

原已核验的Lipid_4临床阶段比较（此次只读取旧表，不重跑）：

|分析|DCIS / invasive样本数|方向一致|跨基因Spearman|
|---|---|---|---|
|overall|45 / 56|2/4|0.4|
|Basal|5 / 11|0/4|−0.2|
|Her2|11 / 6|0/4|−1.0|
|LumA|12 / 19|1/4|0.4|
|LumB|7 / 14|3/4|1.0|
|Normal|10 / 6|2/4|0.4|

来源：此前 malignant_followup/dataset_programme_summary.csv，筛选accession=GSE59246、programme=Lipid_4。新目录另存 `retained_GSE59246_all_subtypes.csv`，原表不改。

**结论：无独立PAM50匹配依据支持只选LumB。** 临床HER2阳性也不能直接证明GSE59246的Her2类别为精确匹配；所有类别继续展示。不能声称匹配后已经改善R2一致性。

本次下载的原文、预印本、BioProject、GSE243168三个样本SOFT、伴随README及来源哈希保留在references和download logs。论文与本地文本关键词包括Sample #1、Samples and sample collection、T2N1M0、ER、PR、HER2、PAM50；缺失项不从表达反推。
''',encoding='utf-8')
 old=read(B/'malignant_followup/dataset_programme_summary.csv');old[old.accession.eq('GSE59246')&old.programme.eq('Lipid_4')].to_csv(O/'retained_GSE59246_all_subtypes.csv',index=False)
 (O/'TERMINOLOGY_LEDGER.md').write_text('''# Terminology and writing argument

Argument: Frozen MORPH orders reveal measured functional heterogeneity whose robustness and external applicability must be separated from lineage validation or superiority over alternative orderings.

|Canonical term|Meaning|Avoid|
|---|---|---|
|MORPH|adopted frozen constructor|renaming another algorithm as MORPH|
|structural branch|topology-only descendant subtree meeting locked thresholds|validated biological lineage|
|intermediate activation|locked four-mean dynamic class|independently confirmed intermediate cell type|
|spatial-block descriptive interval|one-section spatial resampling|patient-level population CI|
|author CAF state|expression-derived cross-sectional reference label|experimental differentiation time|
|clinical receptor status|ER/PR/HER2 in source specimen|PAM50 assignment|

English draft uses Results then explicit limitations, with separate Methods and claim-evidence notes. Audience: computational biology reviewers assessing reproducibility and scope. No core manuscript edits.
''',encoding='utf-8')
 print('Source selection/subtype audits written; all prior subtype results retained')
if __name__=='__main__':main()
