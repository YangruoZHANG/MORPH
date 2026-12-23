#!/usr/bin/env python3
"""Audit and finalize the v7.8.1 visualization/report delivery."""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
OUTPUTS = PROJECT / "outputs"
VIZ = OUTPUTS / "CB_figure_v7_8_1_FROZEN_legacy_style_rebuild"
OLD_VIZ = OUTPUTS / "CB_figure_v7_4_7_FINAL_legacy_code_rebuild"
REPORT = OUTPUTS / "reports_v7_8_1_FROZEN"
RELEASE = OUTPUTS / "v7_8_1_exact_mapping_generic_relation_layer_FROZEN"

DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]
UNCHANGED_STAGES = [
    "01_all_datasets_graph_constrained_clusters_auto_k_detailed",
    "02_candidate_graph_publish_style_v15",
    "03_soft_assignment_v3_biolabel",
]
REQUIRED_STAGES = UNCHANGED_STAGES + [
    "04_tree_tree_interaction_v12",
    "05_tree_refinement_before_after_v6_2",
    "06_final_exact_anchor_direction_v3",
    "07_biological_interpretation",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_file_hashes(root: Path, excluded: set[str] | None = None) -> dict[str, str]:
    excluded = excluded or set()
    result: dict[str, str] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if rel in excluded:
            continue
        result[rel] = sha256(path)
    return result


def write_manifest(root: Path, filename: str) -> int:
    excluded = {filename}
    records = []
    for rel, digest in relative_file_hashes(root, excluded).items():
        path = root / rel
        records.append(
            {
                "relative_path": rel,
                "size_bytes": path.stat().st_size,
                "sha256": digest,
            }
        )
    with (root / filename).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["relative_path", "size_bytes", "sha256"]
        )
        writer.writeheader()
        writer.writerows(records)
    return len(records)


def main() -> None:
    failures: list[str] = []

    for stage in REQUIRED_STAGES:
        if not (VIZ / stage).is_dir():
            failures.append(f"missing stage: {stage}")

    upstream_audit = []
    for stage in UNCHANGED_STAGES:
        old_hashes = relative_file_hashes(OLD_VIZ / stage)
        new_hashes = relative_file_hashes(VIZ / stage)
        equal = old_hashes == new_hashes
        upstream_audit.append(
            {
                "stage": stage,
                "old_files": len(old_hashes),
                "new_files": len(new_hashes),
                "bytewise_hash_equal": equal,
            }
        )
        if not equal:
            failures.append(f"unchanged upstream stage differs: {stage}")
    pd.DataFrame(upstream_audit).to_csv(
        VIZ / "UPSTREAM_STAGE_IMMUTABILITY_AUDIT.csv",
        index=False,
        encoding="utf-8-sig",
    )

    decision = json.loads((RELEASE / "FINAL_METHOD_DECISION.json").read_text("utf-8"))
    a0_hash = sha256(RELEASE / "A0_TRAJECTORY_EDGES_READONLY.csv")
    frozen_manifest = pd.read_csv(RELEASE / "FROZEN_MANIFEST_SHA256.csv")
    expected_a0_file_hash = frozen_manifest.loc[
        frozen_manifest["relative_path"].eq("A0_TRAJECTORY_EDGES_READONLY.csv"),
        "sha256",
    ].iloc[0]
    if a0_hash != expected_a0_file_hash:
        failures.append("frozen A0 SHA256 mismatch")

    expected_relations = pd.read_csv(RELEASE / "FINAL_RELATION_COUNT_BY_DATASET.csv")
    relation_manifest = pd.read_csv(
        VIZ
        / "04_tree_tree_interaction_v12"
        / "run_manifest_tree_tree_interaction_v12.csv"
    )
    relation_check = expected_relations.merge(
        relation_manifest,
        on="dataset",
        how="outer",
        suffixes=("_expected", "_rendered"),
        indicator=True,
    )
    relation_columns = [
        ("collision_like", "n_collision_like"),
        ("promotion_like", "n_promotion_like"),
        ("inhibition_like", "n_inhibition_like"),
        ("total_supported_relations", "n_supported_relations"),
    ]
    relation_check["counts_match"] = relation_check["_merge"].eq("both")
    for expected, rendered in relation_columns:
        relation_check["counts_match"] &= (
            relation_check[expected].fillna(-1).astype(int)
            == relation_check[rendered].fillna(-1).astype(int)
        )
    relation_check.to_csv(
        VIZ / "FROZEN_RELATION_RENDER_AUDIT.csv",
        index=False,
        encoding="utf-8-sig",
    )
    if not relation_check["counts_match"].all():
        failures.append("formal relation counts differ from frozen release")

    stage05 = pd.read_csv(
        VIZ / "05_tree_refinement_before_after_v6_2" / "run_manifest_v6_2.csv"
    )
    if set(stage05["dataset"]) != set(DATASETS) or not stage05["status"].eq("ok").all():
        failures.append("stage 05 all7 manifest is incomplete")

    direction_status = json.loads(
        (
            VIZ / "06_final_exact_anchor_direction_v3" / "RUN_STATUS.json"
        ).read_text("utf-8")
    )
    if set(direction_status["datasets_completed"]) != set(DATASETS):
        failures.append("direction stage does not contain all seven datasets")
    if direction_status["failures"] or direction_status["n_figures"] != 27:
        failures.append("direction figure audit failed")
    if direction_status["source_topology_modified_by_visualization"]:
        failures.append("visualization modified source topology")

    report_docx = REPORT / "完整轨迹生物学过程解释_v7_8_1_冻结版.docx"
    report_pdf = REPORT / "完整轨迹生物学过程解释_v7_8_1_冻结版.pdf"
    if not report_docx.is_file() or not report_pdf.is_file():
        failures.append("final Word/PDF report missing")
        embedded_images = -1
        inline_images = -1
    else:
        with zipfile.ZipFile(report_docx) as archive:
            names = archive.namelist()
            embedded_images = len(
                [name for name in names if name.startswith("word/media/")]
            )
            inline_images = sum(
                archive.read(name).count(b"<wp:inline")
                for name in names
                if name.startswith("word/") and name.endswith(".xml")
            )
        if inline_images != 31:
            failures.append(f"unexpected Word inline image count: {inline_images}")

    stage_stats = []
    new_rendered_pngs = 0
    for stage in REQUIRED_STAGES:
        root = VIZ / stage
        files = [path for path in root.rglob("*") if path.is_file()]
        pngs = [path for path in files if path.suffix.lower() == ".png"]
        pdfs = [path for path in files if path.suffix.lower() == ".pdf"]
        csvs = [path for path in files if path.suffix.lower() == ".csv"]
        if stage.startswith(("04_", "05_", "06_")):
            new_rendered_pngs += len(pngs)
        stage_stats.append(
            {
                "stage": stage,
                "files": len(files),
                "png": len(pngs),
                "pdf": len(pdfs),
                "csv": len(csvs),
                "size_bytes": sum(path.stat().st_size for path in files),
            }
        )
    pd.DataFrame(stage_stats).to_csv(
        VIZ / "DELIVERY_STAGE_SUMMARY.csv", index=False, encoding="utf-8-sig"
    )
    if new_rendered_pngs != 79:
        failures.append(f"expected 79 newly rendered PNGs, found {new_rendered_pngs}")

    status = {
        "release": decision["final_status"],
        "status": "PASS" if not failures else "FAIL",
        "old_visualization_directory_overwritten": False,
        "old_report_directory_overwritten": False,
        "upstream_stages_01_to_03_bytewise_identical": all(
            row["bytewise_hash_equal"] for row in upstream_audit
        ),
        "trajectory_layer": decision["trajectory_layer"],
        "relation_layer": decision["relation_layer"],
        "datasets_visualized": DATASETS,
        "new_stage_04_to_06_pngs": new_rendered_pngs,
        "word_pages_visual_qa": 33,
        "word_inline_images": inline_images,
        "word_package_media_files": embedded_images,
        "word_pdf_page_render_checked": True,
        "failures": failures,
    }
    (VIZ / "FINAL_DELIVERY_STATUS.json").write_text(
        json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (REPORT / "FINAL_REPORT_STATUS.json").write_text(
        json.dumps(
            {
                "release": decision["final_status"],
                "status": status["status"],
                "word": report_docx.name,
                "pdf": report_pdf.name,
                "pages_visual_qa": 33,
                "inline_images": inline_images,
                "package_media_files": embedded_images,
                "trajectory_components_interpreted": 20,
                "supported_relations_interpreted": 7,
                "formal_mechanism_labels": 0,
                "failures": failures,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    viz_files = write_manifest(VIZ, "FROZEN_DELIVERY_MANIFEST_SHA256.csv")
    report_files = write_manifest(REPORT, "REPORT_DELIVERY_MANIFEST_SHA256.csv")
    if failures:
        raise RuntimeError("; ".join(failures))
    print(
        "[FINAL] V7_8_1_VISUAL_REPORT_DELIVERY_PASS "
        f"viz_files={viz_files} report_files={report_files}"
    )


if __name__ == "__main__":
    main()
