#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Batch runner for frozen Truth-First Annotation V2.3.1.

Purpose
-------
Apply the already-piloted ``repair_truth_first_annotation_v2_3_1.py`` to all
project datasets without changing tree/root/metacell structure.

Design principles
-----------------
1. Never use static-panel fallback in a full run.
2. Never guess between multiple candidate V1 workbooks or raw h5ad files.
3. One dataset may fail without stopping the remaining datasets.
4. Every dataset gets an isolated log directory and output directory.
5. Produce MASTER summary files for downstream audit.
6. Resume safely: completed datasets are skipped unless --force is used.

Expected default project layout
-------------------------------
<project-root>/
  algorithm/标签/repair_truth_first_annotation_v2_3_1.py
  data/raw_cell_dense_embedding_bundle/<dataset>/raw_cells.h5ad
  outputs/tme_v7_4_3_2/<dataset>_truth_first_annotation_v1/
      <dataset>_trajectory_node_biological_labels_detailed.xlsx

Example
-------
python algorithm/标签/run_truth_first_annotation_v2_3_1_full.py `
  --project-root "D:\\桌面\\NicheForest" `
  --datasets all

Or explicit datasets:

python algorithm/标签/run_truth_first_annotation_v2_3_1_full.py `
  --project-root "D:\\桌面\\NicheForest" `
  --datasets GSE GSE193460 GSE245582 xenium_breast xenium_lung xenium_melanoma
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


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
    status: str
    reason: str = ""
    input_workbook: str = ""
    raw_h5ad: str = ""
    output_dir: str = ""
    output_workbook: str = ""
    qc_json: str = ""
    log_file: str = ""
    return_code: int | None = None
    duration_seconds: float | None = None
    started_at: str = ""
    finished_at: str = ""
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
            "Run frozen Truth-First Annotation V2.3.1 over multiple datasets, "
            "with strict input discovery, per-dataset logs, resume, and master QC summaries."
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
            "Dataset names, or 'all'. For this project, 'all' defaults to: "
            + ", ".join(DEFAULT_DATASETS)
        ),
    )
    p.add_argument(
        "--tree-version",
        default=DEFAULT_TREE_VERSION,
        help=f"Frozen tree output version. Default: {DEFAULT_TREE_VERSION}",
    )
    p.add_argument(
        "--repair-script",
        type=Path,
        default=None,
        help=(
            "Explicit repair script path. Default: "
            "<project-root>/algorithm/标签/repair_truth_first_annotation_v2_3_1.py"
        ),
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help=(
            "Batch output root. Default: "
            "<project-root>/outputs/truth_first_annotation_v2_3_1_full"
        ),
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Re-run even when both output workbook and QC JSON already exist.",
    )
    p.add_argument(
        "--require-all",
        action="store_true",
        help="Exit non-zero if any dataset is missing/ambiguous/failed/warned.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Only discover and validate inputs; do not execute annotation.",
    )
    return p.parse_args()


def norm_path(path: Path) -> Path:
    return path.expanduser().resolve()


def is_v2_or_later_workbook(path: Path) -> bool:
    name = path.name.lower()
    # We only accept the unversioned V1 detailed workbook as source.
    return bool(re.search(r"_v2(?:_|\.|$)|v2_\d|v2\.\d", name))


def dedupe_paths(paths: Iterable[Path]) -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []
    for p in paths:
        try:
            key = str(p.resolve()).lower()
        except Exception:
            key = str(p.absolute()).lower()
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def discover_v1_workbook(
    project_root: Path,
    tree_version: str,
    dataset: str,
    batch_output_root: Path,
) -> tuple[Path | None, str]:
    """Return a unique source V1 workbook; never guess between multiple candidates."""
    filename = f"{dataset}_trajectory_node_biological_labels_detailed.xlsx"

    exact_candidates = [
        project_root / "outputs" / tree_version / f"{dataset}_truth_first_annotation_v1" / filename,
        project_root / "outputs" / tree_version / dataset / filename,
        project_root / "outputs" / tree_version / f"{dataset}_truth_first_annotation" / filename,
    ]
    exact_existing = [p for p in exact_candidates if p.is_file()]
    exact_existing = dedupe_paths(exact_existing)
    if len(exact_existing) == 1:
        return exact_existing[0], "canonical_exact"
    if len(exact_existing) > 1:
        return None, "AMBIGUOUS_V1_WORKBOOK_CANONICAL: " + " | ".join(map(str, exact_existing))

    output_root = project_root / "outputs"
    if not output_root.exists():
        return None, f"MISSING_OUTPUTS_ROOT: {output_root}"

    candidates: list[Path] = []
    for p in output_root.rglob(filename):
        if not p.is_file():
            continue
        try:
            p.relative_to(batch_output_root)
            continue
        except ValueError:
            pass
        if is_v2_or_later_workbook(p):
            continue
        candidates.append(p)

    candidates = dedupe_paths(candidates)
    if len(candidates) == 1:
        return candidates[0], "recursive_unique"
    if not candidates:
        return None, (
            "MISSING_V1_WORKBOOK: expected e.g. "
            f"{project_root / 'outputs' / tree_version / f'{dataset}_truth_first_annotation_v1' / filename}"
        )
    return None, "AMBIGUOUS_V1_WORKBOOK: " + " | ".join(map(str, candidates))


def discover_raw_h5ad(project_root: Path, dataset: str) -> tuple[Path | None, str]:
    exact = project_root / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cells.h5ad"
    if exact.is_file():
        return exact, "canonical_exact"

    root = project_root / "data" / "raw_cell_dense_embedding_bundle"
    if not root.exists():
        return None, f"MISSING_RAW_BUNDLE_ROOT: {root}"

    candidates = []
    ds_lower = dataset.lower()
    for p in root.rglob("raw_cells.h5ad"):
        path_lower = str(p).lower()
        if ds_lower in path_lower:
            candidates.append(p)
    candidates = dedupe_paths(candidates)

    if len(candidates) == 1:
        return candidates[0], "recursive_unique"
    if not candidates:
        return None, f"MISSING_RAW_H5AD: {exact}"
    return None, "AMBIGUOUS_RAW_H5AD: " + " | ".join(map(str, candidates))


def resolve_datasets(args: argparse.Namespace) -> list[str]:
    requested = [str(x).strip() for x in args.datasets if str(x).strip()]
    if len(requested) == 1 and requested[0].lower() == "all":
        return DEFAULT_DATASETS.copy()
    if any(x.lower() == "all" for x in requested):
        raise ValueError("Do not mix 'all' with explicit dataset names.")
    # Stable de-duplication.
    seen: set[str] = set()
    out: list[str] = []
    for ds in requested:
        if ds not in seen:
            seen.add(ds)
            out.append(ds)
    return out


def load_qc(qc_path: Path) -> dict[str, Any]:
    data = json.loads(qc_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"QC JSON is not an object: {qc_path}")
    return data


def validate_qc(qc: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    if qc.get("annotation_rule_version") != ANNOTATION_VERSION:
        warnings.append(
            f"annotation_rule_version={qc.get('annotation_rule_version')!r}, expected {ANNOTATION_VERSION!r}"
        )
    if qc.get("final_guardrail_violation_count") != 0:
        warnings.append(
            f"final_guardrail_violation_count={qc.get('final_guardrail_violation_count')}"
        )
    if qc.get("state_calibration_lineage_aware") is not True:
        warnings.append(
            f"state_calibration_lineage_aware={qc.get('state_calibration_lineage_aware')!r}"
        )
    panel_source = str(qc.get("panel_gene_source", ""))
    if not panel_source or "STATIC_RULE_MARKER_FALLBACK" in panel_source:
        warnings.append(f"invalid_panel_gene_source={panel_source!r}")
    if int(qc.get("n_unique_nodes", 0) or 0) <= 0:
        warnings.append(f"n_unique_nodes={qc.get('n_unique_nodes')!r}")
    if int(qc.get("n_edges", 0) or 0) < 0:
        warnings.append(f"n_edges={qc.get('n_edges')!r}")
    return warnings


def run_dataset(
    dataset: str,
    project_root: Path,
    tree_version: str,
    repair_script: Path,
    batch_output_root: Path,
    force: bool,
    dry_run: bool,
) -> RunRecord:
    started = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()

    output_dir = batch_output_root / dataset
    logs_dir = batch_output_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / f"{dataset}.log"

    rec = RunRecord(
        dataset=dataset,
        status="PENDING",
        output_dir=str(output_dir),
        log_file=str(log_file),
        started_at=started,
    )

    workbook, wb_reason = discover_v1_workbook(
        project_root=project_root,
        tree_version=tree_version,
        dataset=dataset,
        batch_output_root=batch_output_root,
    )
    if workbook is None:
        rec.status = "MISSING_OR_AMBIGUOUS_INPUT"
        rec.reason = wb_reason
        rec.finished_at = datetime.now().isoformat(timespec="seconds")
        rec.duration_seconds = round(time.perf_counter() - t0, 3)
        return rec
    rec.input_workbook = str(workbook)

    raw_h5ad, raw_reason = discover_raw_h5ad(project_root, dataset)
    if raw_h5ad is None:
        rec.status = "MISSING_OR_AMBIGUOUS_INPUT"
        rec.reason = raw_reason
        rec.finished_at = datetime.now().isoformat(timespec="seconds")
        rec.duration_seconds = round(time.perf_counter() - t0, 3)
        return rec
    rec.raw_h5ad = str(raw_h5ad)

    expected_workbook = output_dir / f"{dataset}_trajectory_node_biological_labels_detailed_v2_3_1.xlsx"
    expected_qc = output_dir / f"{dataset}_annotation_qc_v2_3_1.json"
    rec.output_workbook = str(expected_workbook)
    rec.qc_json = str(expected_qc)

    if dry_run:
        rec.status = "DRY_RUN_READY"
        rec.reason = f"workbook={wb_reason}; raw={raw_reason}"
        rec.finished_at = datetime.now().isoformat(timespec="seconds")
        rec.duration_seconds = round(time.perf_counter() - t0, 3)
        return rec

    if not force and expected_workbook.is_file() and expected_qc.is_file():
        try:
            qc = load_qc(expected_qc)
            warnings = validate_qc(qc)
            rec.qc = qc
            rec.status = "SKIPPED_EXISTING_WITH_WARNINGS" if warnings else "SKIPPED_EXISTING_PASS"
            rec.reason = "; ".join(warnings)
        except Exception as exc:
            rec.status = "EXISTING_OUTPUT_INVALID"
            rec.reason = f"Failed to read existing QC: {type(exc).__name__}: {exc}"
        rec.finished_at = datetime.now().isoformat(timespec="seconds")
        rec.duration_seconds = round(time.perf_counter() - t0, 3)
        return rec

    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(repair_script),
        "--input-workbook",
        str(workbook),
        "--output-dir",
        str(output_dir),
        "--dataset",
        dataset,
        "--raw-h5ad",
        str(raw_h5ad),
    ]

    with log_file.open("w", encoding="utf-8", newline="") as log:
        log.write(f"# dataset: {dataset}\n")
        log.write(f"# started_at: {started}\n")
        log.write(f"# command: {subprocess.list2cmdline(cmd)}\n")
        log.write(f"# source_workbook_discovery: {wb_reason}\n")
        log.write(f"# raw_h5ad_discovery: {raw_reason}\n\n")
        log.flush()
        proc = subprocess.run(
            cmd,
            cwd=project_root,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    rec.return_code = proc.returncode

    if proc.returncode != 0:
        rec.status = "FAILED"
        rec.reason = f"repair script exited with code {proc.returncode}; inspect {log_file}"
    elif not expected_qc.is_file():
        rec.status = "FAILED_OUTPUT_MISSING"
        rec.reason = f"Process exited 0 but QC JSON missing: {expected_qc}"
    elif not expected_workbook.is_file():
        rec.status = "FAILED_OUTPUT_MISSING"
        rec.reason = f"Process exited 0 but output workbook missing: {expected_workbook}"
    else:
        try:
            qc = load_qc(expected_qc)
            rec.qc = qc
            warnings = validate_qc(qc)
            rec.status = "PASS_WITH_AUDIT_WARNINGS" if warnings else "PASS"
            rec.reason = "; ".join(warnings)
        except Exception as exc:
            rec.status = "FAILED_QC_PARSE"
            rec.reason = f"{type(exc).__name__}: {exc}"

    rec.finished_at = datetime.now().isoformat(timespec="seconds")
    rec.duration_seconds = round(time.perf_counter() - t0, 3)
    return rec


def write_master_outputs(records: list[RunRecord], output_root: Path) -> tuple[Path, Path, Path]:
    output_root.mkdir(parents=True, exist_ok=True)
    csv_path = output_root / "MASTER_ANNOTATION_QC_V2_3_1.csv"
    json_path = output_root / "MASTER_ANNOTATION_QC_V2_3_1.json"
    report_path = output_root / "FULL_ANNOTATION_RUN_REPORT.md"

    rows = [r.flat() for r in records]
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    json_payload = {
        "annotation_version": ANNOTATION_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "records": rows,
    }
    json_path.write_text(
        json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    counts: dict[str, int] = {}
    for r in records:
        counts[r.status] = counts.get(r.status, 0) + 1

    lines = [
        "# Full Truth-First Annotation V2.3.1 Run Report",
        "",
        f"- Generated at: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- Annotation version: `{ANNOTATION_VERSION}`",
        f"- Datasets requested: `{len(records)}`",
        "",
        "## Status counts",
        "",
    ]
    for status, count in sorted(counts.items()):
        lines.append(f"- `{status}`: {count}")
    lines.extend(["", "## Dataset results", ""])

    for r in records:
        lines.append(f"### {r.dataset}")
        lines.append("")
        lines.append(f"- Status: `{r.status}`")
        if r.reason:
            lines.append(f"- Reason / warnings: `{r.reason}`")
        lines.append(f"- Input workbook: `{r.input_workbook or 'N/A'}`")
        lines.append(f"- Raw h5ad: `{r.raw_h5ad or 'N/A'}`")
        lines.append(f"- Output workbook: `{r.output_workbook or 'N/A'}`")
        lines.append(f"- QC JSON: `{r.qc_json or 'N/A'}`")
        lines.append(f"- Log: `{r.log_file or 'N/A'}`")
        if r.qc:
            lines.append(
                "- Core QC: "
                f"nodes={r.qc.get('n_unique_nodes')}, "
                f"edges={r.qc.get('n_edges')}, "
                f"identity_conflicts={r.qc.get('n_identity_conflict')}, "
                f"state_conflicts={r.qc.get('n_state_conflict')}, "
                f"guardrail_violations={r.qc.get('final_guardrail_violation_count')}, "
                f"acceptance={r.qc.get('pilot_acceptance')}"
            )
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path, json_path, report_path


def print_record(rec: RunRecord) -> None:
    print(f"[{rec.dataset}] {rec.status}")
    if rec.reason:
        print(f"  reason: {rec.reason}")
    if rec.input_workbook:
        print(f"  input: {rec.input_workbook}")
    if rec.raw_h5ad:
        print(f"  raw:   {rec.raw_h5ad}")
    if rec.output_workbook:
        print(f"  out:   {rec.output_workbook}")
    if rec.qc:
        print(
            "  QC: "
            f"nodes={rec.qc.get('n_unique_nodes')}, "
            f"edges={rec.qc.get('n_edges')}, "
            f"id_conflict={rec.qc.get('n_identity_conflict')}, "
            f"state_conflict={rec.qc.get('n_state_conflict')}, "
            f"guardrail_violation={rec.qc.get('final_guardrail_violation_count')}, "
            f"acceptance={rec.qc.get('pilot_acceptance')}"
        )


def main() -> int:
    args = parse_args()
    project_root = norm_path(args.project_root)
    if not project_root.is_dir():
        print(f"ERROR: project root does not exist: {project_root}", file=sys.stderr)
        return 2

    repair_script = args.repair_script
    if repair_script is None:
        repair_script = project_root / "algorithm" / "标签" / "repair_truth_first_annotation_v2_3_1.py"
    elif not repair_script.is_absolute():
        repair_script = project_root / repair_script
    repair_script = norm_path(repair_script)
    if not repair_script.is_file():
        print(f"ERROR: repair script not found: {repair_script}", file=sys.stderr)
        return 2

    output_root = args.output_root
    if output_root is None:
        output_root = project_root / "outputs" / "truth_first_annotation_v2_3_1_full"
    elif not output_root.is_absolute():
        output_root = project_root / output_root
    output_root = norm_path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    try:
        datasets = resolve_datasets(args)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print("=" * 88)
    print("Truth-First Annotation V2.3.1 — Full Batch Run")
    print(f"project_root : {project_root}")
    print(f"repair_script: {repair_script}")
    print(f"output_root  : {output_root}")
    print(f"tree_version : {args.tree_version}")
    print(f"datasets     : {', '.join(datasets)}")
    print(f"dry_run      : {args.dry_run}")
    print(f"force        : {args.force}")
    print("=" * 88)

    records: list[RunRecord] = []
    for idx, dataset in enumerate(datasets, start=1):
        print(f"\n[{idx}/{len(datasets)}] {dataset}")
        rec = run_dataset(
            dataset=dataset,
            project_root=project_root,
            tree_version=args.tree_version,
            repair_script=repair_script,
            batch_output_root=output_root,
            force=args.force,
            dry_run=args.dry_run,
        )
        records.append(rec)
        print_record(rec)
        # Persist master outputs after every dataset so progress survives interruption.
        write_master_outputs(records, output_root)

    csv_path, json_path, report_path = write_master_outputs(records, output_root)

    print("\n" + "=" * 88)
    print("Batch finished")
    print(f"MASTER CSV : {csv_path}")
    print(f"MASTER JSON: {json_path}")
    print(f"REPORT     : {report_path}")
    print("=" * 88)

    bad_statuses = {
        "MISSING_OR_AMBIGUOUS_INPUT",
        "FAILED",
        "FAILED_OUTPUT_MISSING",
        "FAILED_QC_PARSE",
        "EXISTING_OUTPUT_INVALID",
    }
    if args.require_all:
        bad_statuses = bad_statuses | {
            "PASS_WITH_AUDIT_WARNINGS",
            "SKIPPED_EXISTING_WITH_WARNINGS",
        }

    bad = [r for r in records if r.status in bad_statuses]
    if bad:
        print("\nDatasets needing attention:")
        for r in bad:
            print(f"- {r.dataset}: {r.status} — {r.reason}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
