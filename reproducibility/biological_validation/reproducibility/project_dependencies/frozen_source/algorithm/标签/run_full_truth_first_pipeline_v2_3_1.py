#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Full Truth-First annotation pipeline for NicheForest.

Workflow per dataset
--------------------
1. Discover an existing V1 detailed workbook.
2. If V1 is missing, run:
       annotate_truth_first_metacells_detailed.py
3. Re-discover and validate the generated V1 workbook.
4. Discover the dataset-specific real raw_cells.h5ad.
5. Run frozen repair:
       repair_truth_first_annotation_v2_3_1.py
6. Validate V2.3.1 workbook + QC JSON.
7. Continue to the next dataset even if one dataset fails.
8. Export master CSV / JSON / Markdown report.

Important principles
--------------------
- Never silently use a V2/V2.3.1 workbook as V1 input.
- Never choose arbitrarily between multiple V1 workbooks.
- Never use static panel fallback in the full run.
- Never substitute another dataset's raw h5ad.
- Existing valid V2.3.1 outputs are resumed/skipped unless --force-v2 is used.
- Existing V1 workbooks are reused unless --force-v1 is used.

Recommended PowerShell usage
----------------------------
Dry run:
    python algorithm\\标签\\run_full_truth_first_pipeline_v2_3_1.py `
      --project-root "D:\\桌面\\NicheForest" `
      --datasets all `
      --dry-run

Full run:
    python algorithm\\标签\\run_full_truth_first_pipeline_v2_3_1.py `
      --project-root "D:\\桌面\\NicheForest" `
      --datasets all

Only the five datasets currently missing V1:
    python algorithm\\标签\\run_full_truth_first_pipeline_v2_3_1.py `
      --project-root "D:\\桌面\\NicheForest" `
      --datasets GSE GSE193460 GSE245582 xenium_lung xenium_melanoma
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

PIPELINE_VERSION = "truth_first_full_pipeline_v2.3.1"
ANNOTATION_VERSION = "truth_first_annotation_v2.3.1"
DEFAULT_TREE_VERSION = "tme_v7_4_3_2"

DEFAULT_DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
]

QC_KEYS = [
    "annotation_rule_version",
    "n_unique_nodes",
    "n_trajectory_specific_node_rows",
    "n_edges",
    "n_label_changed",
    "label_changed_fraction",
    "n_display_label_changed",
    "display_label_changed_fraction",
    "identity_confidence_high",
    "identity_confidence_medium",
    "identity_confidence_low",
    "state_confidence_high",
    "state_confidence_medium",
    "state_confidence_low",
    "overall_confidence_high",
    "overall_confidence_medium",
    "overall_confidence_low",
    "n_identity_ambiguity",
    "n_identity_conflict",
    "n_state_multi_program",
    "n_state_conflict",
    "mean_strict_state_program_count",
    "state_calibration_lineage_aware",
    "state_calibration_reference_counts",
    "n_b_plasma_nodes_excluded_from_tnk_specific_calibration",
    "n_identity_cross_lineage_conflict",
    "n_identity_resolved_mixed_lymphoid",
    "n_selected_state_not_top_scoring",
    "n_selected_state_below_best_by_gt_0_10",
    "n_selected_state_not_calibrated_top1",
    "n_old_state_retained_after_calibration",
    "n_old_state_rejected_as_noncompetitive",
    "n_guardrail_applied",
    "final_guardrail_violation_count",
    "n_small_metacells_lt20",
    "n_very_small_metacells_lt10",
    "median_metacell_n_cells",
    "panel_gene_source",
    "pilot_acceptance",
]


@dataclass
class RunRecord:
    dataset: str

    final_status: str = "PENDING"
    reason: str = ""

    v1_status: str = "PENDING"
    v1_return_code: int | None = None
    v1_workbook: str = ""
    v1_log_file: str = ""

    raw_h5ad: str = ""

    v2_status: str = "PENDING"
    v2_return_code: int | None = None
    v2_output_dir: str = ""
    v2_workbook: str = ""
    v2_qc_json: str = ""
    v2_log_file: str = ""

    started_at: str = ""
    finished_at: str = ""
    duration_seconds: float | None = None

    qc: dict[str, Any] | None = None

    def flat(self) -> dict[str, Any]:
        out = asdict(self)
        qc = out.pop("qc") or {}
        for key in QC_KEYS:
            out[key] = qc.get(key, "")
        return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Generate missing Truth-First V1 detailed workbooks and then run frozen "
            "Truth-First Annotation V2.3.1 across multiple NicheForest datasets."
        )
    )
    p.add_argument(
        "--project-root",
        type=Path,
        required=True,
        help="NicheForest project root, e.g. D:\\桌面\\NicheForest",
    )
    p.add_argument(
        "--datasets",
        nargs="+",
        default=["all"],
        help=(
            "Dataset names or 'all'. 'all' defaults to: "
            + ", ".join(DEFAULT_DATASETS)
        ),
    )
    p.add_argument(
        "--version",
        default=DEFAULT_TREE_VERSION,
        help=f"Frozen tree/output version passed to V1 script. Default: {DEFAULT_TREE_VERSION}",
    )
    p.add_argument(
        "--v1-script",
        type=Path,
        default=None,
        help=(
            "Explicit V1 generator. Default: "
            "<project-root>/algorithm/标签/annotate_truth_first_metacells_detailed.py"
        ),
    )
    p.add_argument(
        "--repair-script",
        type=Path,
        default=None,
        help=(
            "Explicit V2.3.1 repair script. Default: "
            "<project-root>/algorithm/标签/repair_truth_first_annotation_v2_3_1.py"
        ),
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help=(
            "Final V2.3.1 output root. Default: "
            "<project-root>/outputs/truth_first_annotation_v2_3_1_full"
        ),
    )
    p.add_argument(
        "--force-v1",
        action="store_true",
        help="Regenerate V1 even when one valid V1 detailed workbook already exists.",
    )
    p.add_argument(
        "--force-v2",
        action="store_true",
        help="Rerun V2.3.1 even when output workbook and QC JSON already exist.",
    )
    p.add_argument(
        "--v1-only",
        action="store_true",
        help="Generate/discover V1 workbooks only; do not run V2.3.1.",
    )
    p.add_argument(
        "--skip-v1-generation",
        action="store_true",
        help="Do not generate missing V1 workbooks; only use existing V1 inputs.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Only inspect what would run; do not execute V1 or V2 scripts.",
    )
    p.add_argument(
        "--require-all",
        action="store_true",
        help="Return non-zero if any dataset is not PASS or PASS_WITH_AUDIT_WARNINGS.",
    )
    return p.parse_args()


def normalize_datasets(values: list[str]) -> list[str]:
    if len(values) == 1 and values[0].lower() == "all":
        return DEFAULT_DATASETS.copy()

    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def dedupe_paths(paths: Iterable[Path]) -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []
    for path in paths:
        try:
            key = str(path.resolve()).lower()
        except Exception:
            key = str(path.absolute()).lower()
        if key not in seen:
            seen.add(key)
            out.append(path)
    return out


def is_v2_or_later_workbook(path: Path) -> bool:
    name = path.name.lower()
    return bool(
        re.search(r"_v2(?:_|\.|$)", name)
        or re.search(r"v2[_\.]\d", name)
        or "v2_3_1" in name
    )


def discover_v1_workbook(
    project_root: Path,
    version: str,
    dataset: str,
    output_root: Path,
) -> tuple[Path | None, str]:
    """
    Strictly discover the unversioned V1 detailed workbook.

    Never choose arbitrarily between multiple candidates.
    """
    filename = f"{dataset}_trajectory_node_biological_labels_detailed.xlsx"

    canonical_candidates = [
        project_root / "outputs" / version / f"{dataset}_truth_first_annotation_v1" / filename,
        project_root / "outputs" / version / dataset / filename,
        project_root / "outputs" / version / f"{dataset}_truth_first_annotation" / filename,
    ]

    exact = dedupe_paths([p for p in canonical_candidates if p.is_file()])
    if len(exact) == 1:
        return exact[0], "canonical_exact"
    if len(exact) > 1:
        return None, (
            "AMBIGUOUS_V1_WORKBOOK_CANONICAL: "
            + " | ".join(str(p) for p in exact)
        )

    outputs_dir = project_root / "outputs"
    if not outputs_dir.is_dir():
        return None, f"MISSING_OUTPUTS_ROOT: {outputs_dir}"

    candidates: list[Path] = []
    for path in outputs_dir.rglob(filename):
        if not path.is_file():
            continue

        # Never use files generated by this full V2 run.
        try:
            path.resolve().relative_to(output_root.resolve())
            continue
        except ValueError:
            pass

        if is_v2_or_later_workbook(path):
            continue

        candidates.append(path)

    candidates = dedupe_paths(candidates)

    if len(candidates) == 1:
        return candidates[0], "recursive_unique"
    if len(candidates) == 0:
        return None, (
            "MISSING_V1_WORKBOOK: expected e.g. "
            + str(canonical_candidates[0])
        )

    return None, (
        "AMBIGUOUS_V1_WORKBOOK_RECURSIVE: "
        + " | ".join(str(p) for p in candidates)
    )


def discover_raw_h5ad(
    project_root: Path,
    dataset: str,
) -> tuple[Path | None, str]:
    """
    Strict dataset-specific raw h5ad discovery.

    Priority 1: exact canonical raw-cell bundle.
    Priority 2: unique dataset-specific raw_cells.h5ad under project/data.
    Never use another dataset's h5ad.
    """
    canonical = (
        project_root
        / "data"
        / "raw_cell_dense_embedding_bundle"
        / dataset
        / "raw_cells.h5ad"
    )
    if canonical.is_file():
        return canonical, "canonical_raw_bundle"

    data_root = project_root / "data"
    if not data_root.is_dir():
        return None, f"MISSING_DATA_ROOT: {data_root}"

    candidates: list[Path] = []

    # Exact file name, but require dataset name in parent path components.
    dataset_lower = dataset.lower()
    for path in data_root.rglob("raw_cells.h5ad"):
        if not path.is_file():
            continue
        parent_text = "/".join(part.lower() for part in path.parts)
        if dataset_lower in parent_text:
            candidates.append(path)

    # Additional conservative exact dataset filename forms.
    additional_exact = [
        data_root / f"{dataset}.h5ad",
        data_root / dataset / f"{dataset}.h5ad",
        data_root / dataset / "raw_cells.h5ad",
    ]
    candidates.extend([p for p in additional_exact if p.is_file()])
    candidates = dedupe_paths(candidates)

    if len(candidates) == 1:
        return candidates[0], "unique_dataset_specific"
    if len(candidates) == 0:
        return None, (
            "MISSING_RAW_H5AD: expected canonical path "
            + str(canonical)
        )

    return None, (
        "AMBIGUOUS_RAW_H5AD: "
        + " | ".join(str(p) for p in candidates)
    )


def run_command(
    cmd: list[str],
    log_file: Path,
    cwd: Path,
) -> subprocess.CompletedProcess[str]:
    log_file.parent.mkdir(parents=True, exist_ok=True)

    started = datetime.now().isoformat(timespec="seconds")
    pretty_cmd = subprocess.list2cmdline(cmd)

    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    content = [
        f"started_at: {started}",
        f"finished_at: {datetime.now().isoformat(timespec='seconds')}",
        f"return_code: {proc.returncode}",
        "",
        "COMMAND",
        "-------",
        pretty_cmd,
        "",
        "STDOUT",
        "------",
        proc.stdout or "",
        "",
        "STDERR",
        "------",
        proc.stderr or "",
        "",
    ]
    log_file.write_text("\n".join(content), encoding="utf-8")
    return proc


def load_qc(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"QC JSON is not a JSON object: {path}")
    return payload


def validate_qc(qc: dict[str, Any], raw_h5ad: Path) -> list[str]:
    warnings: list[str] = []

    if qc.get("annotation_rule_version") != ANNOTATION_VERSION:
        warnings.append(
            "unexpected annotation_rule_version="
            + str(qc.get("annotation_rule_version"))
        )

    if int(qc.get("final_guardrail_violation_count", -1)) != 0:
        warnings.append(
            "final_guardrail_violation_count="
            + str(qc.get("final_guardrail_violation_count"))
        )

    if not bool(qc.get("state_calibration_lineage_aware", False)):
        warnings.append("state_calibration_lineage_aware is not true")

    panel_source = str(qc.get("panel_gene_source", ""))
    if "STATIC_RULE_MARKER_FALLBACK" in panel_source.upper():
        warnings.append("static panel fallback detected")

    # The repair script should report the same real raw h5ad path.
    if panel_source:
        try:
            reported = Path(panel_source).resolve()
            expected = raw_h5ad.resolve()
            if reported != expected:
                warnings.append(
                    f"panel_gene_source mismatch: reported={reported}, expected={expected}"
                )
        except Exception:
            warnings.append(f"could not compare panel_gene_source={panel_source}")

    return warnings


def expected_v2_paths(
    output_root: Path,
    dataset: str,
) -> tuple[Path, Path, Path]:
    out_dir = output_root / dataset
    workbook = (
        out_dir
        / f"{dataset}_trajectory_node_biological_labels_detailed_v2_3_1.xlsx"
    )
    qc_json = out_dir / f"{dataset}_annotation_qc_v2_3_1.json"
    return out_dir, workbook, qc_json


def run_dataset(
    *,
    project_root: Path,
    version: str,
    dataset: str,
    v1_script: Path,
    repair_script: Path,
    output_root: Path,
    dry_run: bool,
    force_v1: bool,
    force_v2: bool,
    v1_only: bool,
    skip_v1_generation: bool,
) -> RunRecord:
    rec = RunRecord(dataset=dataset)
    rec.started_at = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()

    logs_root = output_root / "logs"
    v1_log = logs_root / f"{dataset}_v1_generation.log"
    v2_log = logs_root / f"{dataset}_v2_3_1_repair.log"
    rec.v1_log_file = str(v1_log)
    rec.v2_log_file = str(v2_log)

    out_dir, expected_v2_workbook, expected_qc_json = expected_v2_paths(
        output_root, dataset
    )
    rec.v2_output_dir = str(out_dir)
    rec.v2_workbook = str(expected_v2_workbook)
    rec.v2_qc_json = str(expected_qc_json)

    # ------------------------------------------------------------------
    # Stage 1: discover / generate V1
    # ------------------------------------------------------------------
    v1_workbook, v1_reason = discover_v1_workbook(
        project_root, version, dataset, output_root
    )

    need_generate_v1 = force_v1 or v1_workbook is None

    # Ambiguity is not a reason to overwrite by default.
    if v1_workbook is None and v1_reason.startswith("AMBIGUOUS_"):
        rec.v1_status = "AMBIGUOUS_INPUT"
        rec.final_status = "FAILED_INPUT_AMBIGUOUS"
        rec.reason = v1_reason
        rec.finished_at = datetime.now().isoformat(timespec="seconds")
        rec.duration_seconds = round(time.perf_counter() - t0, 3)
        return rec

    if need_generate_v1:
        if skip_v1_generation:
            rec.v1_status = "MISSING_V1_SKIPPED"
            rec.final_status = "FAILED_MISSING_V1"
            rec.reason = v1_reason
            rec.finished_at = datetime.now().isoformat(timespec="seconds")
            rec.duration_seconds = round(time.perf_counter() - t0, 3)
            return rec

        if dry_run:
            rec.v1_status = "WOULD_GENERATE_V1"
        else:
            cmd_v1 = [
                sys.executable,
                str(v1_script),
                "--project-root",
                str(project_root),
                "--dataset",
                dataset,
                "--version",
                version,
            ]

            print(f"  [V1] generating detailed workbook...")
            proc_v1 = run_command(cmd_v1, v1_log, project_root)
            rec.v1_return_code = proc_v1.returncode

            if proc_v1.returncode != 0:
                rec.v1_status = "V1_GENERATION_FAILED"
                rec.final_status = "FAILED_V1"
                rec.reason = (
                    f"V1 generator exited with code {proc_v1.returncode}; "
                    f"inspect {v1_log}"
                )
                rec.finished_at = datetime.now().isoformat(timespec="seconds")
                rec.duration_seconds = round(time.perf_counter() - t0, 3)
                return rec

            # Mandatory re-discovery after V1 generation.
            v1_workbook, v1_reason = discover_v1_workbook(
                project_root, version, dataset, output_root
            )
            if v1_workbook is None:
                rec.v1_status = "V1_OUTPUT_NOT_FOUND_OR_AMBIGUOUS"
                rec.final_status = "FAILED_V1_OUTPUT"
                rec.reason = (
                    "V1 process exited 0 but detailed workbook could not be "
                    f"uniquely discovered: {v1_reason}"
                )
                rec.finished_at = datetime.now().isoformat(timespec="seconds")
                rec.duration_seconds = round(time.perf_counter() - t0, 3)
                return rec

            rec.v1_status = "V1_GENERATED"
    else:
        rec.v1_status = "V1_REUSED_EXISTING"

    if v1_workbook is not None:
        rec.v1_workbook = str(v1_workbook)

    if v1_only:
        rec.final_status = (
            "DRY_RUN_V1_ONLY" if dry_run else "PASS_V1_ONLY"
        )
        rec.finished_at = datetime.now().isoformat(timespec="seconds")
        rec.duration_seconds = round(time.perf_counter() - t0, 3)
        return rec

    # During dry-run, V1 may not exist yet, so we can only report that V2
    # would run after successful V1 generation.
    if dry_run and v1_workbook is None:
        raw_h5ad, raw_reason = discover_raw_h5ad(project_root, dataset)
        if raw_h5ad is None:
            rec.raw_h5ad = ""
            rec.v2_status = "WOULD_BLOCK_ON_RAW_H5AD"
            rec.final_status = "DRY_RUN_NEEDS_ATTENTION"
            rec.reason = raw_reason
        else:
            rec.raw_h5ad = str(raw_h5ad)
            rec.v2_status = "WOULD_RUN_AFTER_V1"
            rec.final_status = "DRY_RUN_READY_AFTER_V1"
            rec.reason = "V1 missing now; full run will generate V1 first."
        rec.finished_at = datetime.now().isoformat(timespec="seconds")
        rec.duration_seconds = round(time.perf_counter() - t0, 3)
        return rec

    # ------------------------------------------------------------------
    # Stage 2: discover the real raw h5ad
    # ------------------------------------------------------------------
    raw_h5ad, raw_reason = discover_raw_h5ad(project_root, dataset)
    if raw_h5ad is None:
        rec.v2_status = "RAW_H5AD_MISSING_OR_AMBIGUOUS"
        rec.final_status = "FAILED_RAW_H5AD"
        rec.reason = raw_reason
        rec.finished_at = datetime.now().isoformat(timespec="seconds")
        rec.duration_seconds = round(time.perf_counter() - t0, 3)
        return rec

    rec.raw_h5ad = str(raw_h5ad)

    # ------------------------------------------------------------------
    # Stage 3: resume existing V2.3.1 if valid and not forced
    # ------------------------------------------------------------------
    if (
        not force_v2
        and expected_v2_workbook.is_file()
        and expected_qc_json.is_file()
    ):
        try:
            qc = load_qc(expected_qc_json)
            rec.qc = qc
            warnings = validate_qc(qc, raw_h5ad)
            rec.v2_status = (
                "V2_REUSED_WITH_WARNINGS" if warnings else "V2_REUSED_EXISTING"
            )
            rec.final_status = (
                "PASS_WITH_AUDIT_WARNINGS" if warnings else "PASS"
            )
            rec.reason = "; ".join(warnings)
        except Exception as exc:
            rec.v2_status = "EXISTING_V2_INVALID"
            rec.final_status = "FAILED_EXISTING_V2_QC"
            rec.reason = f"{type(exc).__name__}: {exc}"

        rec.finished_at = datetime.now().isoformat(timespec="seconds")
        rec.duration_seconds = round(time.perf_counter() - t0, 3)
        return rec

    if dry_run:
        rec.v2_status = "WOULD_RUN_V2_3_1"
        rec.final_status = "DRY_RUN_READY"
        rec.reason = ""
        rec.finished_at = datetime.now().isoformat(timespec="seconds")
        rec.duration_seconds = round(time.perf_counter() - t0, 3)
        return rec

    # ------------------------------------------------------------------
    # Stage 4: execute frozen V2.3.1 repair
    # ------------------------------------------------------------------
    assert v1_workbook is not None

    out_dir.mkdir(parents=True, exist_ok=True)

    cmd_v2 = [
        sys.executable,
        str(repair_script),
        "--input-workbook",
        str(v1_workbook),
        "--output-dir",
        str(out_dir),
        "--dataset",
        dataset,
        "--raw-h5ad",
        str(raw_h5ad),
    ]

    print(f"  [V2.3.1] repairing with frozen rules...")
    proc_v2 = run_command(cmd_v2, v2_log, project_root)
    rec.v2_return_code = proc_v2.returncode

    if proc_v2.returncode != 0:
        rec.v2_status = "V2_REPAIR_FAILED"
        rec.final_status = "FAILED_V2"
        rec.reason = (
            f"V2.3.1 repair exited with code {proc_v2.returncode}; "
            f"inspect {v2_log}"
        )
        rec.finished_at = datetime.now().isoformat(timespec="seconds")
        rec.duration_seconds = round(time.perf_counter() - t0, 3)
        return rec

    if not expected_v2_workbook.is_file():
        rec.v2_status = "V2_OUTPUT_WORKBOOK_MISSING"
        rec.final_status = "FAILED_V2_OUTPUT"
        rec.reason = f"Expected workbook missing: {expected_v2_workbook}"
        rec.finished_at = datetime.now().isoformat(timespec="seconds")
        rec.duration_seconds = round(time.perf_counter() - t0, 3)
        return rec

    if not expected_qc_json.is_file():
        rec.v2_status = "V2_OUTPUT_QC_MISSING"
        rec.final_status = "FAILED_V2_OUTPUT"
        rec.reason = f"Expected QC JSON missing: {expected_qc_json}"
        rec.finished_at = datetime.now().isoformat(timespec="seconds")
        rec.duration_seconds = round(time.perf_counter() - t0, 3)
        return rec

    try:
        qc = load_qc(expected_qc_json)
        rec.qc = qc
        warnings = validate_qc(qc, raw_h5ad)

        rec.v2_status = (
            "V2_COMPLETED_WITH_WARNINGS" if warnings else "V2_COMPLETED"
        )
        rec.final_status = (
            "PASS_WITH_AUDIT_WARNINGS" if warnings else "PASS"
        )
        rec.reason = "; ".join(warnings)
    except Exception as exc:
        rec.v2_status = "V2_QC_PARSE_FAILED"
        rec.final_status = "FAILED_V2_QC"
        rec.reason = f"{type(exc).__name__}: {exc}"

    rec.finished_at = datetime.now().isoformat(timespec="seconds")
    rec.duration_seconds = round(time.perf_counter() - t0, 3)
    return rec


def write_master_outputs(
    records: list[RunRecord],
    output_root: Path,
) -> tuple[Path, Path, Path]:
    output_root.mkdir(parents=True, exist_ok=True)

    csv_path = output_root / "MASTER_FULL_ANNOTATION_QC_V2_3_1.csv"
    json_path = output_root / "MASTER_FULL_ANNOTATION_QC_V2_3_1.json"
    report_path = output_root / "FULL_TRUTH_FIRST_PIPELINE_REPORT.md"

    rows = [record.flat() for record in records]

    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "pipeline_version": PIPELINE_VERSION,
        "annotation_version": ANNOTATION_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "records": rows,
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    status_counts: dict[str, int] = {}
    for record in records:
        status_counts[record.final_status] = (
            status_counts.get(record.final_status, 0) + 1
        )

    lines = [
        "# Full Truth-First Annotation Pipeline Report",
        "",
        f"- Generated at: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- Pipeline version: `{PIPELINE_VERSION}`",
        f"- Annotation version: `{ANNOTATION_VERSION}`",
        f"- Datasets requested: `{len(records)}`",
        "",
        "## Final status counts",
        "",
    ]

    for status, count in sorted(status_counts.items()):
        lines.append(f"- `{status}`: {count}")

    lines.extend(["", "## Dataset results", ""])

    for record in records:
        lines.extend(
            [
                f"### {record.dataset}",
                "",
                f"- Final status: `{record.final_status}`",
                f"- V1 status: `{record.v1_status}`",
                f"- V2 status: `{record.v2_status}`",
                f"- V1 workbook: `{record.v1_workbook or 'N/A'}`",
                f"- Raw h5ad: `{record.raw_h5ad or 'N/A'}`",
                f"- V2 workbook: `{record.v2_workbook or 'N/A'}`",
                f"- V1 log: `{record.v1_log_file or 'N/A'}`",
                f"- V2 log: `{record.v2_log_file or 'N/A'}`",
            ]
        )

        if record.reason:
            lines.append(f"- Reason / warnings: `{record.reason}`")

        if record.qc:
            lines.extend(
                [
                    f"- Unique nodes: `{record.qc.get('n_unique_nodes', 'N/A')}`",
                    f"- Edges: `{record.qc.get('n_edges', 'N/A')}`",
                    f"- Identity conflicts: `{record.qc.get('n_identity_conflict', 'N/A')}`",
                    f"- State conflicts: `{record.qc.get('n_state_conflict', 'N/A')}`",
                    f"- Final guardrail violations: `{record.qc.get('final_guardrail_violation_count', 'N/A')}`",
                    f"- Acceptance: `{record.qc.get('pilot_acceptance', 'N/A')}`",
                ]
            )

        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path, json_path, report_path


def print_record_summary(record: RunRecord) -> None:
    print(f"[{record.dataset}] {record.final_status}")
    print(f"  V1: {record.v1_status}")
    if record.v1_workbook:
        print(f"  V1 workbook: {record.v1_workbook}")

    if record.raw_h5ad:
        print(f"  raw: {record.raw_h5ad}")

    print(f"  V2: {record.v2_status}")

    if record.v2_workbook:
        print(f"  V2 workbook: {record.v2_workbook}")

    if record.qc:
        qc = record.qc
        print(
            "  QC: "
            f"nodes={qc.get('n_unique_nodes')}, "
            f"edges={qc.get('n_edges')}, "
            f"id_conflict={qc.get('n_identity_conflict')}, "
            f"state_conflict={qc.get('n_state_conflict')}, "
            f"guardrail_violation={qc.get('final_guardrail_violation_count')}, "
            f"acceptance={qc.get('pilot_acceptance')}"
        )

    if record.reason:
        print(f"  reason/warnings: {record.reason}")


def main() -> int:
    args = parse_args()

    project_root = args.project_root.expanduser().resolve()
    datasets = normalize_datasets(args.datasets)

    v1_script = (
        args.v1_script.expanduser().resolve()
        if args.v1_script
        else (
            project_root
            / "algorithm"
            / "标签"
            / "annotate_truth_first_metacells_detailed.py"
        )
    )

    repair_script = (
        args.repair_script.expanduser().resolve()
        if args.repair_script
        else (
            project_root
            / "algorithm"
            / "标签"
            / "repair_truth_first_annotation_v2_3_1.py"
        )
    )

    output_root = (
        args.output_root.expanduser().resolve()
        if args.output_root
        else (
            project_root
            / "outputs"
            / "truth_first_annotation_v2_3_1_full"
        )
    )

    # Hard input validation before doing anything.
    if not project_root.is_dir():
        print(f"[FATAL] Project root not found: {project_root}", file=sys.stderr)
        return 2

    if not v1_script.is_file():
        print(f"[FATAL] V1 script not found: {v1_script}", file=sys.stderr)
        return 2

    if not args.v1_only and not repair_script.is_file():
        print(
            f"[FATAL] V2.3.1 repair script not found: {repair_script}",
            file=sys.stderr,
        )
        return 2

    output_root.mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    print("NicheForest Full Truth-First Annotation Pipeline")
    print(f"Project root : {project_root}")
    print(f"Tree version : {args.version}")
    print(f"Datasets     : {', '.join(datasets)}")
    print(f"V1 script    : {v1_script}")
    print(f"Repair script: {repair_script}")
    print(f"Output root  : {output_root}")
    print(f"Dry run      : {args.dry_run}")
    print("=" * 96)

    records: list[RunRecord] = []

    for index, dataset in enumerate(datasets, start=1):
        print()
        print(f"[{index}/{len(datasets)}] {dataset}")

        record = run_dataset(
            project_root=project_root,
            version=args.version,
            dataset=dataset,
            v1_script=v1_script,
            repair_script=repair_script,
            output_root=output_root,
            dry_run=args.dry_run,
            force_v1=args.force_v1,
            force_v2=args.force_v2,
            v1_only=args.v1_only,
            skip_v1_generation=args.skip_v1_generation,
        )
        records.append(record)
        print_record_summary(record)

    master_csv, master_json, report_md = write_master_outputs(
        records, output_root
    )

    print()
    print("=" * 96)
    print("Full batch finished")
    print(f"MASTER CSV : {master_csv}")
    print(f"MASTER JSON: {master_json}")
    print(f"REPORT     : {report_md}")
    print("=" * 96)

    accepted = {"PASS", "PASS_WITH_AUDIT_WARNINGS", "PASS_V1_ONLY"}
    bad = [record for record in records if record.final_status not in accepted]

    if bad:
        print()
        print("Datasets needing attention:")
        for record in bad:
            print(
                f"- {record.dataset}: {record.final_status}"
                + (f" — {record.reason}" if record.reason else "")
            )

    if args.require_all and bad:
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
