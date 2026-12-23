from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
TARGET = OUTPUTS / "NicheForest_v7_8_1_FINAL_COMPLETE_RESULTS_20260801"
CURRENT_VIZ = OUTPUTS / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]

STAGES = [
    (
        "01_clustering",
        "01_all_datasets_graph_constrained_clusters_auto_k_detailed",
        "冻结输入的graph-constrained聚类可视化；使用最终选定轨迹适配降维，聚类本身未修改。",
    ),
    (
        "02_candidate_graph",
        "02_candidate_graph_publish_style_v15",
        "BASE_ONLY root-specific候选图；使用最终选定轨迹适配降维，正式候选边未修改。",
    ),
    (
        "03_soft_assignment",
        "03_soft_assignment_v3_biolabel",
        "fixed-boundary Markov soft multi-root membership；使用最终选定轨迹适配降维，membership未修改。",
    ),
]


def link_file(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def link_tree(source: Path, destination: Path) -> dict[str, int]:
    modes = {"hardlink": 0, "copy": 0}
    destination.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        target = destination / relative
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif path.is_file() and "__pycache__" not in path.parts:
            modes[link_file(path, target)] += 1
    return modes


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_stats(path: Path) -> tuple[int, int]:
    files = [item for item in path.rglob("*") if item.is_file()]
    return len(files), sum(item.stat().st_size for item in files)


def main() -> None:
    if not TARGET.exists():
        raise FileNotFoundError(TARGET)
    delivery_root = TARGET / "01_visualizations_by_pipeline_step"
    modes = {"hardlink": 0, "copy": 0}
    for delivery_name, source_name, _ in STAGES:
        destination = delivery_root / delivery_name
        if destination.exists() and any(destination.iterdir()):
            raise RuntimeError(
                f"Destination must be emptied by the guarded refresh step before relinking: {destination}"
            )
        stage_modes = link_tree(CURRENT_VIZ / source_name, destination)
        for key in modes:
            modes[key] += stage_modes[key]

    qa_root = TARGET / "03_frozen_formal_results_and_audits" / "03_visualization_QA"
    qa_root.mkdir(parents=True, exist_ok=True)
    for name in [
        "FINAL_EMBEDDING_STAGES_01_03_COORDINATE_AUDIT.csv",
        "FINAL_EMBEDDING_STAGES_01_03_FIGURE_CONTRACT.md",
        "FINAL_EMBEDDING_STAGES_01_03_QA_REPORT.md",
    ]:
        source = CURRENT_VIZ / name
        if source.exists():
            modes[link_file(source, qa_root / f"{CURRENT_VIZ.name}__{name}")] += 1

    script_source = ROOT / "algorithm" / "visualization" / "rebuild_v7_8_1_stages_01_03_final_embedding.py"
    script_destination = (
        TARGET
        / "04_reproduction_code_and_method_docs"
        / "01_visualization_pipeline"
        / script_source.name
    )
    modes[link_file(script_source, script_destination)] += 1

    provenance_path = TARGET / "00_START_HERE" / "SOURCE_PROVENANCE.csv"
    rows = read_csv(provenance_path)
    stage_lookup = {f"01_visualizations_by_pipeline_step/{name}": (source, description) for name, source, description in STAGES}
    for row in rows:
        key = row["delivery_path"]
        if key in stage_lookup:
            source_name, description = stage_lookup[key]
            source = CURRENT_VIZ / source_name
            count, size = stage_stats(TARGET / key)
            row.update(
                source_path=str(source),
                description=description,
                file_count=str(count),
                logical_size_bytes=str(size),
            )
    write_csv(
        provenance_path,
        ["delivery_path", "source_path", "description", "file_count", "logical_size_bytes"],
        rows,
    )

    visual_rows: list[dict[str, object]] = []
    for path in sorted(delivery_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".png", ".pdf", ".svg", ".tif", ".tiff"}:
            continue
        relative = path.relative_to(delivery_root)
        dataset = next((name for name in DATASETS if name in relative.parts), "all7_or_summary")
        visual_rows.append(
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
        visual_rows,
    )

    readme_path = TARGET / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    marker = "## 统一降维口径"
    section = (
        "## 统一降维口径\n\n"
        "Stage 01–06 均使用同一套最终选定的轨迹适配二维嵌入。GSE、GSE245582、"
        "xenium_breast、xenium_lung、xenium_melanoma 和 xenium_pancreatic 已更换为"
        "新选定坐标；GSE193460 根据预先定义的选择规则保留 current_display。该调整仅作用于"
        "可视化坐标，未改变聚类标签、候选边、soft assignment、root、pseudotime 或冻结 A0 树。\n\n"
    )
    if marker not in readme:
        readme = readme.replace("## 文件存储说明", section + "## 文件存储说明")
    else:
        start = readme.index(marker)
        end = readme.find("\n## ", start + len(marker))
        if end < 0:
            end = len(readme)
        readme = readme[:start] + section.rstrip() + "\n" + readme[end:]
    readme = readme.replace("共索引到 411 个可视化文件", f"共索引到 {len(visual_rows)} 个可视化文件")
    readme_path.write_text(readme, encoding="utf-8")

    status_path = TARGET / "05_delivery_manifests" / "DELIVERY_STATUS.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status.update(
        visualization_files_indexed=len(visual_rows),
        all_stages_use_final_selected_embedding=True,
        embedding_changed_datasets=6,
        embedding_retained_current_display=["GSE193460"],
        early_stage_coordinate_audit=(
            "03_frozen_formal_results_and_audits/03_visualization_QA/"
            f"{CURRENT_VIZ.name}__FINAL_EMBEDDING_STAGES_01_03_COORDINATE_AUDIT.csv"
        ),
        early_stage_refresh_link_modes=modes,
        failures=[],
        status="PASS",
    )
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest_path = TARGET / "05_delivery_manifests" / "ALL_FILES_SHA256.csv"
    manifest_rows: list[dict[str, object]] = []
    for path in sorted(TARGET.rglob("*")):
        if path.is_file() and path != manifest_path:
            manifest_rows.append(
                {
                    "relative_path": path.relative_to(TARGET).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    write_csv(manifest_path, ["relative_path", "size_bytes", "sha256"], manifest_rows)

    audit = read_csv(CURRENT_VIZ / "FINAL_EMBEDDING_STAGES_01_03_COORDINATE_AUDIT.csv")
    if len(audit) != 7:
        raise RuntimeError("Coordinate audit does not contain seven datasets")
    forbidden = [
        "formal_clusters_modified",
        "candidate_edges_modified",
        "soft_membership_modified",
        "frozen_A0_modified",
    ]
    if any(str(row.get(field, "")).lower() not in {"false", "0"} for row in audit for field in forbidden):
        raise RuntimeError("A formal object was modified during coordinate refresh")
    print(
        "[FINAL] DELIVERY_EARLY_STAGES_FINAL_EMBEDDING_REFRESH_PASS "
        f"visuals={len(visual_rows)} hardlinks={modes['hardlink']} copies={modes['copy']}"
    )


if __name__ == "__main__":
    main()
