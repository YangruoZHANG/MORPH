from __future__ import annotations

import csv
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

from docx import Document
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "outputs" / "reports_v7_8_1_FROZEN"
VIZ_REPORT_DIR = (
    ROOT
    / "outputs"
    / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
    / "07_biological_interpretation"
)
RELEASE_DIR = ROOT / "outputs" / "v7_8_1_exact_mapping_generic_relation_layer_FROZEN"
DOCX_NAME = "完整轨迹生物学过程解释_v7_8_1_冻结版.docx"
PDF_NAME = "完整轨迹生物学过程解释_v7_8_1_冻结版.pdf"
EVIDENCE_NAME = "BIOLOGICAL_INTERPRETATION_LITERATURE_EVIDENCE_AUDIT.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    docx = REPORT_DIR / DOCX_NAME
    pdf = REPORT_DIR / PDF_NAME
    evidence = REPORT_DIR / EVIDENCE_NAME
    for path in (docx, pdf, evidence):
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(path)

    method = json.loads((RELEASE_DIR / "FINAL_METHOD_DECISION.json").read_text(encoding="utf-8"))
    relation_rows = read_csv(RELEASE_DIR / "FINAL_SUPPORTED_RELATION_EDGES.csv")
    relation_counts = Counter(row["relation_type"] for row in relation_rows)
    expected = method["relation_layer"]
    assert len(relation_rows) == expected["supported_relations"] == 7
    assert relation_counts["collision_like"] == expected["supported_collision_like"] == 1
    assert relation_counts["promotion_like"] == expected["supported_promotion_like"] == 6
    assert relation_counts["inhibition_like"] == expected["supported_inhibition_like"] == 0
    assert method["trajectory_layer"]["internal_edges"] == 45034
    assert method["trajectory_layer"]["added_edges"] == 0
    assert method["trajectory_layer"]["removed_edges"] == 0

    evidence_rows = read_csv(evidence)
    if len(evidence_rows) != 11:
        raise RuntimeError(f"Expected 11 literature-audit rows, found {len(evidence_rows)}")

    word = Document(docx)
    inline_images = len(word.inline_shapes)
    if inline_images != 31:
        raise RuntimeError(f"Expected 31 inline images, found {inline_images}")
    with zipfile.ZipFile(docx) as archive:
        package_media_files = sum(
            name.startswith("word/media/") and not name.endswith("/")
            for name in archive.namelist()
        )
    pages = len(PdfReader(pdf).pages)
    if pages != 38:
        raise RuntimeError(f"Expected 38 visually audited pages, found {pages}")

    report_text = "\n".join(
        [paragraph.text for paragraph in word.paragraphs]
        + [
            paragraph.text
            for table in word.tables
            for row in table.rows
            for cell in row.cells
            for paragraph in cell.paragraphs
        ]
    )
    required_text = [
        "轨迹 GSE245582-A — IFN相关与固醇代谢适应状态之间的结构轴",
        "轨迹 breast-A — 腔面样增殖状态向CLDN4/CEACAM6/KLF5高表达上皮状态重塑",
        "轨迹 lung-C — 气道样上皮向CFTR/ELF5相关炎症-修复状态重塑",
        "轨迹 pancreatic-A — 导管-免疫多compartment空间生态轨迹",
        "promotion-like 定向预测性分支响应关联",
        "外部文献支持与论文级证据边界",
        "doi:10.1016/j.cell.2022.02.015",
        "doi:10.1038/s41467-025-58511-0",
    ]
    forbidden_text = [
        "轨迹 GSE245582-A — IFN响应后黑色素身份减弱与固醇代谢适应",
        "轨迹 breast-A — 增殖活跃腔面样上皮向分化上皮状态重塑",
        "轨迹 lung-C — 气道样上皮向CFTR/ELF5介导的炎症-修复状态重塑",
        "轨迹 pancreatic-A — 导管上皮边界向细胞毒T细胞富集生态位",
    ]
    for value in required_text:
        if value not in report_text:
            raise RuntimeError(f"Required report text missing: {value}")
    for value in forbidden_text:
        if value in report_text:
            raise RuntimeError(f"Superseded report text remains: {value}")

    status = {
        "release": method["final_status"],
        "status": "PASS",
        "revision": "LITERATURE_VERIFIED_BIOLOGICAL_TERMINOLOGY_REVISION_2026_08_01",
        "word": DOCX_NAME,
        "pdf": PDF_NAME,
        "pages_visual_qa": pages,
        "inline_images": inline_images,
        "package_media_files": package_media_files,
        "trajectory_components_interpreted": method["trajectory_layer"]["root_conditioned_trajectory_systems"],
        "trajectory_internal_edges": method["trajectory_layer"]["internal_edges"],
        "trajectory_edges_added": method["trajectory_layer"]["added_edges"],
        "trajectory_edges_removed": method["trajectory_layer"]["removed_edges"],
        "supported_relations_interpreted": len(relation_rows),
        "supported_collision_like": relation_counts["collision_like"],
        "supported_promotion_like": relation_counts["promotion_like"],
        "supported_inhibition_like": relation_counts["inhibition_like"],
        "formal_mechanism_labels": expected["formal_mechanism_labels"],
        "literature_evidence_rows": len(evidence_rows),
        "literature_references": 11,
        "failures": [],
    }
    (REPORT_DIR / "FINAL_REPORT_STATUS.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    VIZ_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for source in (docx, pdf, evidence, REPORT_DIR / "FINAL_REPORT_STATUS.json"):
        shutil.copy2(source, VIZ_REPORT_DIR / source.name)

    manifest = REPORT_DIR / "REPORT_DELIVERY_MANIFEST_SHA256.csv"
    paths = sorted(
        path
        for path in REPORT_DIR.rglob("*")
        if path.is_file() and path != manifest
    )
    with manifest.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["relative_path", "size_bytes", "sha256"])
        for path in paths:
            writer.writerow([path.relative_to(REPORT_DIR).as_posix(), path.stat().st_size, sha256(path)])

    viz_manifest = VIZ_REPORT_DIR / "BIOLOGICAL_REPORT_REVISION_MANIFEST_SHA256.csv"
    viz_paths = sorted(
        path
        for path in VIZ_REPORT_DIR.iterdir()
        if path.is_file() and path != viz_manifest
    )
    with viz_manifest.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file_name", "size_bytes", "sha256"])
        for path in viz_paths:
            writer.writerow([path.name, path.stat().st_size, sha256(path)])

    for name in (DOCX_NAME, PDF_NAME, EVIDENCE_NAME, "FINAL_REPORT_STATUS.json"):
        if sha256(REPORT_DIR / name) != sha256(VIZ_REPORT_DIR / name):
            raise RuntimeError(f"Sync hash mismatch: {name}")
    print("[FINAL] V7_8_1_BIOLOGICAL_INTERPRETATION_LITERATURE_REVISION_PASS")


if __name__ == "__main__":
    main()
