from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
TARGET = OUTPUTS / "NicheForest_v7_8_1_FINAL_COMPLETE_RESULTS_20260801"
LEGACY_FROZEN = OUTPUTS / "CB_figure_v7_8_1_FROZEN_legacy_style_rebuild"
CURRENT_VIZ = OUTPUTS / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
REPORTS = OUTPUTS / "reports_v7_8_1_FROZEN"
FROZEN_RELEASE = OUTPUTS / "v7_8_1_exact_mapping_generic_relation_layer_FROZEN"
EMBEDDING = OUTPUTS / "v7_8_1_frozen_A0_trajectory_aware_embedding"
FULL_REPRODUCTION = ROOT / "NicheForest_v7_4_6_all7_reproduction_bundle"
DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]


def link_file(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def link_tree(source: Path, destination: Path, exclude_names: set[str] | None = None) -> Counter:
    exclude_names = exclude_names or set()
    counts: Counter = Counter()
    for path in sorted(source.rglob("*")):
        if any(part in exclude_names for part in path.parts):
            continue
        relative = path.relative_to(source)
        target = destination / relative
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            counts[link_file(path, target)] += 1
    return counts


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if TARGET.exists():
        raise FileExistsError(f"Refusing to overwrite existing delivery: {TARGET}")
    for required in (LEGACY_FROZEN, CURRENT_VIZ, REPORTS, FROZEN_RELEASE, EMBEDDING):
        if not required.exists():
            raise FileNotFoundError(required)

    TARGET.mkdir(parents=True)
    link_modes: Counter = Counter()
    source_map: list[dict[str, object]] = []

    stages = [
        (
            "01_visualizations_by_pipeline_step/01_clustering",
            CURRENT_VIZ / "01_all_datasets_graph_constrained_clusters_auto_k_detailed",
            "冻结输入的graph-constrained聚类可视化；使用最终选定轨迹适配降维，聚类本身未修改。",
        ),
        (
            "01_visualizations_by_pipeline_step/02_candidate_graph",
            CURRENT_VIZ / "02_candidate_graph_publish_style_v15",
            "BASE_ONLY root-specific候选图；使用最终选定轨迹适配降维，正式候选边未修改。",
        ),
        (
            "01_visualizations_by_pipeline_step/03_soft_assignment",
            CURRENT_VIZ / "03_soft_assignment_v3_biolabel",
            "fixed-boundary Markov soft multi-root membership；使用最终选定轨迹适配降维，membership未修改。",
        ),
        (
            "01_visualizations_by_pipeline_step/04_tree_tree_relations",
            CURRENT_VIZ / "04_tree_tree_interaction_v12",
            "v7.8.1 exact-mapping正式跨树关系与逐条生物学解释。",
        ),
        (
            "01_visualizations_by_pipeline_step/05_tree_reconstruction_before_after",
            CURRENT_VIZ / "05_tree_refinement_before_after_v6_2",
            "候选图与冻结A0 component MST的前后对比。",
        ),
        (
            "01_visualizations_by_pipeline_step/06_direction_and_pseudotime",
            CURRENT_VIZ / "06_final_exact_anchor_direction_v3",
            "exact-anchor constrained方向、伪时间和连通代表轨迹图。",
        ),
        (
            "01_visualizations_by_pipeline_step/07_biological_interpretation",
            CURRENT_VIZ / "07_biological_interpretation",
            "完整论文级生物学解释Word/PDF、文献证据表和报告状态。",
        ),
    ]
    for destination_relative, source, description in stages:
        destination = TARGET / destination_relative
        counts = link_tree(source, destination, {"__pycache__"})
        link_modes.update(counts)
        files = [path for path in destination.rglob("*") if path.is_file()]
        source_map.append(
            {
                "delivery_path": destination_relative,
                "source_path": str(source),
                "description": description,
                "file_count": len(files),
                "logical_size_bytes": sum(path.stat().st_size for path in files),
            }
        )

    report_destination = TARGET / "02_reports_and_detailed_explanations"
    counts = link_tree(REPORTS, report_destination, {"__pycache__"})
    link_modes.update(counts)
    report_files = [path for path in report_destination.rglob("*") if path.is_file()]
    source_map.append(
        {
            "delivery_path": "02_reports_and_detailed_explanations",
            "source_path": str(REPORTS),
            "description": "主生物学报告、20条轨迹证据、关系层审计和文献证据边界。",
            "file_count": len(report_files),
            "logical_size_bytes": sum(path.stat().st_size for path in report_files),
        }
    )

    formal_destination = TARGET / "03_frozen_formal_results_and_audits/01_v7_8_1_relation_layer_FROZEN"
    counts = link_tree(FROZEN_RELEASE, formal_destination, {"__pycache__"})
    link_modes.update(counts)
    embedding_destination = TARGET / "03_frozen_formal_results_and_audits/02_trajectory_aware_embedding_audit"
    counts = link_tree(EMBEDDING, embedding_destination, {"__pycache__"})
    link_modes.update(counts)

    qa_destination = TARGET / "03_frozen_formal_results_and_audits/03_visualization_QA"
    qa_destination.mkdir(parents=True, exist_ok=True)
    qa_sources = []
    for source_root in (LEGACY_FROZEN, CURRENT_VIZ):
        for path in sorted(source_root.iterdir()):
            if path.is_file() and path.suffix.lower() in {".csv", ".json", ".md"}:
                destination = qa_destination / f"{source_root.name}__{path.name}"
                link_modes[link_file(path, destination)] += 1
                qa_sources.append(path)

    code_root = TARGET / "04_reproduction_code_and_method_docs"
    stage_code = code_root / "01_visualization_pipeline"
    legacy_script_names = [
        "make_v7_4_6_current_clusters_legacy_three_panel.py",
        "make_final_candidate_graph_publish_style_v15.py",
        "make_soft_assignment_visualization_v3.py",
    ]
    for name in legacy_script_names:
        source = LEGACY_FROZEN / "scripts" / "source" / name
        link_modes[link_file(source, stage_code / name)] += 1
    current_script_names = [
        "build_v7_8_1_frozen_A0_trajectory_aware_embedding.py",
        "rebuild_v7_8_1_stages_01_03_final_embedding.py",
        "tree_refinement_before_after_v7_8_1_connected_embedding.py",
        "visualize_v7_8_1_frozen_relations_legacy_v12.py",
        "visualize_v7_8_1_exact_anchor_direction_trajectory_embedding.py",
        "compute_v7_8_1_frozen_representative_trajectory_evidence.py",
        "export_v7_8_1_relation_biological_interpretations.py",
        "build_v7_8_1_frozen_biological_report_trajectory_embedding.py",
        "finalize_v7_8_1_biological_interpretation_literature_revision.py",
    ]
    for name in current_script_names:
        source = ROOT / "algorithm" / "visualization" / name
        link_modes[link_file(source, stage_code / name)] += 1
    release_code_destination = code_root / "02_relation_layer_frozen_code"
    link_modes.update(link_tree(FROZEN_RELEASE / "code", release_code_destination, {"__pycache__"}))

    method_docs_destination = code_root / "03_method_docs"
    method_docs = [
        ROOT / "algorithm" / "NicheForest_REPRODUCIBILITY_README.md",
        ROOT / "algorithm" / "CASCAT-MR-CMI-E-Gate_v7.4_Truth-First_FROZEN.md",
        ROOT / "algorithm" / "TRUTH_FIRST_ANNOTATION_V3_2_METHODS_FROZEN.md",
        FULL_REPRODUCTION / "README.md",
        FULL_REPRODUCTION / "PACKAGE_VALIDATION_REPORT.md",
    ]
    for source in method_docs:
        if source.exists():
            prefix = "reproduction_bundle__" if source.parent == FULL_REPRODUCTION else ""
            link_modes[link_file(source, method_docs_destination / f"{prefix}{source.name}")] += 1

    relation_master = (
        TARGET
        / "01_visualizations_by_pipeline_step"
        / "04_tree_tree_relations"
        / "ALL7_FROZEN_RELATION_BIOLOGICAL_INTERPRETATION.csv"
    )
    relation_rows = read_csv(relation_master)
    relation_md = [
        "# 跨树关系与生物学解释快速索引",
        "",
        "正式关系不是分子因果机制。collision-like表示空间汇聚关联；promotion-like表示定向预测性分支响应关联。",
        "",
        "| 数据集 | 关系 | 类型/状态 | 轨迹双方 | 综合解释 | 证据边界 |",
        "|---|---|---|---|---|---|",
    ]
    for row in relation_rows:
        pair = f"{row['source_trajectory_process']}；{row['receiver_trajectory_process']}"
        cells = [
            row["dataset"],
            row["relation_id"],
            f"{row['relation_type']} / {row['formal_status']}",
            pair,
            row["integrated_biological_interpretation"],
            row["formal_evidence_and_boundary"],
        ]
        relation_md.append("| " + " | ".join(value.replace("|", "\\|").replace("\n", " ") for value in cells) + " |")
    (TARGET / "00_START_HERE").mkdir(parents=True, exist_ok=True)
    (TARGET / "00_START_HERE" / "TREE_TREE_RELATION_BIOLOGY_QUICK_INDEX.md").write_text(
        "\n".join(relation_md) + "\n", encoding="utf-8"
    )

    flow = """# NicheForest v7.8.1 正式流程

原始细胞/空间转录组数据
→ graph-constrained clustering
→ TME-aware metacell 与 exact cluster-root anchors
→ fixed-boundary Markov soft multi-root membership
→ BASE_ONLY root-specific candidate graph
→ component-wise MST（冻结 A0）
→ exact-anchor constrained direction 与 pseudotime
→ exact-mapping generic cross-tree relation layer
→ 轨迹和跨树关系的生物学解释及文献边界审计

冻结事实：20 个 root-conditioned trajectory systems；45,034 条内部边；新增 0、删除 0；
跨树关系为 1 条 collision-like、6 条 promotion-like、0 条 inhibition-like；正式机制特异标签为 0。

可视化坐标口径：Stage 01–06 全部使用预先选择并冻结的最终轨迹适配二维嵌入；
GSE、GSE245582、xenium_breast、xenium_lung、xenium_melanoma、xenium_pancreatic 使用新选定坐标，
GSE193460 按选择规则保留 current_display。坐标替换不改变任何正式聚类、候选边、membership 或 A0 拓扑。
"""
    (TARGET / "00_START_HERE" / "PIPELINE_FLOW.md").write_text(flow, encoding="utf-8")

    reproduction_pointer = f"""# 完整复现数据包位置

本交付目录包含最终结果、全部阶段可视化、正式报告、解释表、审计表和对应核心代码。

为避免重复占用约 1.7 GB，完整输入数据和运行环境没有再次复制。原始完整复现包保留在：

`{FULL_REPRODUCTION}`

复现时先阅读本目录 `04_reproduction_code_and_method_docs/03_method_docs/reproduction_bundle__README.md`，
再从上述完整复现包运行。正式关系层以本目录 `03_frozen_formal_results_and_audits/01_v7_8_1_relation_layer_FROZEN/` 为准。
"""
    (code_root / "FULL_REPRODUCTION_BUNDLE_LOCATION.md").write_text(reproduction_pointer, encoding="utf-8")

    source_map.extend(
        [
            {
                "delivery_path": "03_frozen_formal_results_and_audits/01_v7_8_1_relation_layer_FROZEN",
                "source_path": str(FROZEN_RELEASE),
                "description": "正式冻结关系层、A0只读边、mapping/network/reproducibility审计。",
                "file_count": len([p for p in formal_destination.rglob("*") if p.is_file()]),
                "logical_size_bytes": sum(p.stat().st_size for p in formal_destination.rglob("*") if p.is_file()),
            },
            {
                "delivery_path": "03_frozen_formal_results_and_audits/02_trajectory_aware_embedding_audit",
                "source_path": str(EMBEDDING),
                "description": "七数据集降维候选评分、选择结果和坐标审计。",
                "file_count": len([p for p in embedding_destination.rglob("*") if p.is_file()]),
                "logical_size_bytes": sum(p.stat().st_size for p in embedding_destination.rglob("*") if p.is_file()),
            },
        ]
    )
    write_csv(
        TARGET / "00_START_HERE" / "SOURCE_PROVENANCE.csv",
        ["delivery_path", "source_path", "description", "file_count", "logical_size_bytes"],
        source_map,
    )

    visual_index: list[dict[str, object]] = []
    visualization_root = TARGET / "01_visualizations_by_pipeline_step"
    for path in sorted(visualization_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".png", ".pdf", ".svg", ".tif", ".tiff"}:
            continue
        relative = path.relative_to(visualization_root)
        dataset = next((name for name in DATASETS if name in relative.parts), "all7_or_summary")
        visual_index.append(
            {
                "stage": relative.parts[0],
                "dataset": dataset,
                "relative_path": relative.as_posix(),
                "format": path.suffix.lower().lstrip("."),
                "size_bytes": path.stat().st_size,
            }
        )
    write_csv(
        TARGET / "00_START_HERE" / "ALL_VISUALIZATIONS_INDEX.csv",
        ["stage", "dataset", "relative_path", "format", "size_bytes"],
        visual_index,
    )

    readme = f"""# NicheForest v7.8.1 最终完整结果交付包

这是唯一建议交付给合作者浏览的总目录。内容按实际建树步骤编号整理；原有输出未覆盖。

## 最先打开

1. `00_START_HERE/PIPELINE_FLOW.md`：方法流程。
2. `00_START_HERE/ALL_VISUALIZATIONS_INDEX.csv`：全部图的阶段和数据集索引。
3. `01_visualizations_by_pipeline_step/`：从聚类到生物学解释的七阶段结果。
4. `02_reports_and_detailed_explanations/完整轨迹生物学过程解释_v7_8_1_冻结版.docx`：论文级详细报告。
5. `00_START_HERE/TREE_TREE_RELATION_BIOLOGY_QUICK_INDEX.md`：跨树关系逐条解释。

## 目录

- `01_visualizations_by_pipeline_step/01_clustering/`：七数据集正式聚类图。
- `01_visualizations_by_pipeline_step/02_candidate_graph/`：root-specific候选图。
- `01_visualizations_by_pipeline_step/03_soft_assignment/`：soft multi-root membership。
- `01_visualizations_by_pipeline_step/04_tree_tree_relations/`：正式跨树关系总图、局部图和解释CSV。
- `01_visualizations_by_pipeline_step/05_tree_reconstruction_before_after/`：候选图与冻结A0 MST前后对比。
- `01_visualizations_by_pipeline_step/06_direction_and_pseudotime/`：exact-anchor方向、伪时间和连通代表轨迹。
- `01_visualizations_by_pipeline_step/07_biological_interpretation/`：主Word/PDF报告和文献证据审计。
- `02_reports_and_detailed_explanations/`：主报告、20条轨迹证据及全部解释审计。
- `03_frozen_formal_results_and_audits/`：正式冻结图、关系层、mapping和降维审计。
- `04_reproduction_code_and_method_docs/`：生成这些结果的核心代码和方法文档。
- `05_delivery_manifests/`：完整文件清单、SHA256和交付状态。

## 冻结版本

`V7_8_1_EXACT_MAPPING_GENERIC_RELATION_LAYER_FROZEN`

- 20 个 root-conditioned trajectory systems；
- A0 内部轨迹边 45,034 条；新增 0，删除 0；
- 1 条 collision-like spatial convergence；
- 6 条 promotion-like directed predictive branch-response associations；
- 0 条 inhibition-like；
- 正式机制特异标签 0。

## 统一降维口径

Stage 01–06 均使用同一套最终选定的轨迹适配二维嵌入。六个数据集更换为新选定坐标；GSE193460 根据预先定义的选择规则保留 current_display。该调整仅作用于可视化坐标，未改变聚类标签、候选边、soft assignment、root、pseudotime 或冻结 A0 树。

## 文件存储说明

为避免同一磁盘上再次占用数百MB，本目录优先使用NTFS硬链接整理既有正式文件。它们是可直接打开、复制和压缩的普通文件；即使删除旧路径，本目录中的文件仍然存在。若打包为ZIP，压缩包会包含完整文件内容。

## 解释边界

轨迹解释对象是完整 representative component，不是root本身。方向是固定拓扑上的约束方向，不等同于实验时间、RNA velocity、谱系追踪或因果顺序。跨树关系是机制中性的模型支持关系，不应写成真实物理碰撞、分子促进、反馈环或已验证因果机制。

共索引到 {len(visual_index)} 个可视化文件。完整来源映射见 `00_START_HERE/SOURCE_PROVENANCE.csv`。
"""
    (TARGET / "README.md").write_text(readme, encoding="utf-8")

    required_stage_dirs = [TARGET / destination for destination, _, _ in stages]
    failures: list[str] = []
    for path in required_stage_dirs:
        if not path.exists() or not any(item.is_file() for item in path.rglob("*")):
            failures.append(f"missing_or_empty:{path.relative_to(TARGET).as_posix()}")
    for stage in required_stage_dirs[:6]:
        present = {path.name for path in stage.iterdir() if path.is_dir()}
        missing = sorted(set(DATASETS) - present)
        if missing:
            failures.append(f"datasets_missing:{stage.name}:{','.join(missing)}")

    delivery_dir = TARGET / "05_delivery_manifests"
    delivery_dir.mkdir(parents=True, exist_ok=True)
    status = {
        "release": "V7_8_1_EXACT_MAPPING_GENERIC_RELATION_LAYER_FROZEN",
        "status": "PASS" if not failures else "FAIL",
        "organized_at": "2026-08-01",
        "visualization_files_indexed": len(visual_index),
        "datasets": DATASETS,
        "pipeline_stages": 7,
        "hardlinked_files": link_modes["hardlink"],
        "copied_files": link_modes["copy"],
        "trajectory_systems": 20,
        "trajectory_internal_edges": 45034,
        "supported_collision_like": 1,
        "supported_promotion_like": 6,
        "supported_inhibition_like": 0,
        "formal_mechanism_labels": 0,
        "all_stages_use_final_selected_embedding": True,
        "embedding_changed_datasets": 6,
        "embedding_retained_current_display": ["GSE193460"],
        "early_stage_coordinate_audit": "03_frozen_formal_results_and_audits/03_visualization_QA/CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild__FINAL_EMBEDDING_STAGES_01_03_COORDINATE_AUDIT.csv",
        "full_reproduction_bundle_not_duplicated": str(FULL_REPRODUCTION),
        "failures": failures,
    }
    (delivery_dir / "DELIVERY_STATUS.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    manifest_path = delivery_dir / "ALL_FILES_SHA256.csv"
    manifest_rows: list[dict[str, object]] = []
    for path in sorted(TARGET.rglob("*")):
        if not path.is_file() or path == manifest_path:
            continue
        manifest_rows.append(
            {
                "relative_path": path.relative_to(TARGET).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    write_csv(manifest_path, ["relative_path", "size_bytes", "sha256"], manifest_rows)
    if failures:
        raise RuntimeError("; ".join(failures))
    print(f"[FINAL] COMPLETE_RESULTS_DELIVERY_PASS {TARGET}")


if __name__ == "__main__":
    main()
