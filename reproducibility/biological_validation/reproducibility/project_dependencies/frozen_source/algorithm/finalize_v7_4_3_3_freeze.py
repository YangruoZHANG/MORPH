#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Finalize the reproducible v7.4.3.3 NicheForest tree run.

This is a metadata/provenance-only finalizer. It:
1. verifies the accepted run and replicate have identical scientific artifacts;
2. corrects the stale v7.4.3.2 method label in v7.4.3.3 metadata/code;
3. confirms that no scientific artifact changed during the correction;
4. writes final freeze manifests and a limitations register.

It never rebuilds metacells, roots, memberships, pseudotime, or trees.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

OLD_METHOD = "CASCAT-MR-CMI-E-Gate_v7.4.3.2_Truth-First"
NEW_METHOD = "CASCAT-MR-CMI-E-Gate_v7.4.3.3_Truth-First-Anchor-Bridge"
DATASETS = (
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
)

# Files that define the scientific result and must not change during metadata repair.
CRITICAL_SCIENTIFIC_FILES = (
    "cell_to_metacell_mapping.csv",
    "metacell_summary.csv",
    "resolved_roots.csv",
    "active_root_assignment_final.csv",
    "membership_A_sharp_final.csv",
    "root_connectivity_audit.csv",
    "edge_truth_gate_audit.csv",
    "trajectory_truth_gate_by_root.csv",
    "final_selected_full_tree_edges.csv",
    "final_selected_backbone_tree_edges.csv",
    "final_constrained_pseudotime_by_root.csv",
)

# Metadata files may contain the stale method label and are safe to repair.
TEXT_METADATA_SUFFIXES = {".csv", ".json", ".md", ".txt"}


@dataclass(frozen=True)
class HashRecord:
    dataset: str
    relative_path: str
    size_bytes: int
    sha256: str


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_text_preserve(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("unknown", raw, 0, 1, f"Cannot decode {path}")


def replace_method_label(path: Path, dry_run: bool = False) -> int:
    if not path.is_file() or path.suffix.lower() not in TEXT_METADATA_SUFFIXES | {".py"}:
        return 0
    try:
        text, encoding = read_text_preserve(path)
    except UnicodeDecodeError:
        return 0
    count = text.count(OLD_METHOD)
    if count and not dry_run:
        # Keep source/output text consistently UTF-8 after the metadata-only correction.
        path.write_text(text.replace(OLD_METHOD, NEW_METHOD), encoding="utf-8", newline="")
    return count


def collect_critical_hashes(run_root: Path) -> list[HashRecord]:
    records: list[HashRecord] = []
    for dataset in DATASETS:
        ds_dir = run_root / dataset
        if not ds_dir.is_dir():
            raise FileNotFoundError(f"Missing dataset directory: {ds_dir}")
        for name in CRITICAL_SCIENTIFIC_FILES:
            path = ds_dir / name
            if not path.exists():
                # Empty/abstained datasets may legitimately omit some final tables.
                continue
            records.append(
                HashRecord(
                    dataset=dataset,
                    relative_path=f"{dataset}/{name}",
                    size_bytes=path.stat().st_size,
                    sha256=sha256_file(path),
                )
            )
    return records


def records_to_map(records: Iterable[HashRecord]) -> dict[str, HashRecord]:
    return {r.relative_path: r for r in records}


def compare_runs(run_a: Path, run_b: Path) -> list[dict[str, object]]:
    a_map = records_to_map(collect_critical_hashes(run_a))
    b_map = records_to_map(collect_critical_hashes(run_b))
    keys = sorted(set(a_map) | set(b_map))
    rows: list[dict[str, object]] = []
    for key in keys:
        a = a_map.get(key)
        b = b_map.get(key)
        rows.append(
            {
                "relative_path": key,
                "run_a_exists": a is not None,
                "run_b_exists": b is not None,
                "run_a_sha256": a.sha256 if a else "",
                "run_b_sha256": b.sha256 if b else "",
                "identical": bool(a and b and a.sha256 == b.sha256),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else ["empty"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        if rows:
            writer.writerows(rows)


def verify_repro_report(repro_dir: Path) -> None:
    report = repro_dir / "REPRODUCIBILITY_REPORT.md"
    comparison = repro_dir / "REPRODUCIBILITY_COMPARISON.csv"
    if not report.exists() or not comparison.exists():
        raise FileNotFoundError(
            "Missing reproducibility audit files. Expected "
            f"{report} and {comparison}."
        )
    text = report.read_text(encoding="utf-8", errors="replace")
    if "PASS" not in text or "7/7" not in text:
        raise RuntimeError("Reproducibility report does not show PASS (7/7).")


def patch_locations(project_root: Path, run_roots: list[Path]) -> list[dict[str, object]]:
    targets: list[Path] = []
    source_file = (
        project_root
        / "algorithm"
        / "CASCAT-MR-CMI-E-Gate_v7.4.3.3_anchor_bridge"
        / "cascat_v7_4_3_3_truth_first.py"
    )
    if not source_file.exists():
        raise FileNotFoundError(f"Missing v7.4.3.3 source file: {source_file}")
    targets.append(source_file)

    for run_root in run_roots:
        # Restrict replacement to known metadata/report files. Scientific tables do not
        # contain the method label and are never rewritten.
        known = [
            run_root / "MASTER_TREE_QC.csv",
            run_root / "MASTER_TREE_QC.json",
            run_root / "FULL_TREE_RUN_REPORT.md",
        ]
        for dataset in DATASETS:
            ds = run_root / dataset
            known.extend(
                [
                    ds / "truth_first_validation_overview.csv",
                    ds / "run_summary.json",
                    ds / "method_output_manifest.csv",
                ]
            )
        targets.extend(path for path in known if path.exists())

    rows: list[dict[str, object]] = []
    for path in targets:
        backup = path.with_suffix(path.suffix + ".pre_v7_4_3_3_label_fix.bak")
        count = replace_method_label(path, dry_run=True)
        if count:
            if not backup.exists():
                shutil.copy2(path, backup)
            replaced = replace_method_label(path, dry_run=False)
        else:
            replaced = 0
        rows.append(
            {
                "path": str(path),
                "old_label_occurrences": count,
                "replacements_applied": replaced,
                "backup_created": bool(count and backup.exists()),
            }
        )
    return rows


def dataset_summary(run_root: Path) -> list[dict[str, object]]:
    master = run_root / "MASTER_TREE_QC.csv"
    if not master.exists():
        raise FileNotFoundError(f"Missing {master}")
    import pandas as pd

    df = pd.read_csv(master, low_memory=False)
    required = {"dataset", "status", "root_count", "unique_node_count", "edge_count"}
    if not required.issubset(df.columns):
        raise ValueError(f"MASTER_TREE_QC.csv missing columns: {sorted(required - set(df.columns))}")
    rows = []
    for row in df.itertuples(index=False):
        rows.append(
            {
                "dataset": str(row.dataset),
                "status": str(row.status),
                "final_root_count": int(row.root_count),
                "final_node_count": int(row.unique_node_count),
                "final_edge_count": int(row.edge_count),
                "bridge_rescued_root_count": int(getattr(row, "bridge_rescued_root_count", 0)),
                "bridge_rescued_edge_count": int(getattr(row, "bridge_rescued_edge_count", 0)),
                "selected_roots": str(getattr(row, "selected_root_identities", "")),
            }
        )
    return rows


def write_reports(
    freeze_dir: Path,
    run_a: Path,
    run_b: Path,
    comparison_rows: list[dict[str, object]],
    hash_rows: list[HashRecord],
    patch_rows: list[dict[str, object]],
) -> None:
    freeze_dir.mkdir(parents=True, exist_ok=True)
    write_csv(freeze_dir / "REPLICATE_SCIENTIFIC_FILE_COMPARISON.csv", comparison_rows)
    write_csv(
        freeze_dir / "FINAL_SCIENTIFIC_FILE_FINGERPRINTS.csv",
        [
            {
                "dataset": r.dataset,
                "relative_path": r.relative_path,
                "size_bytes": r.size_bytes,
                "sha256": r.sha256,
            }
            for r in hash_rows
        ],
    )
    write_csv(freeze_dir / "METHOD_LABEL_REPAIR_AUDIT.csv", patch_rows)
    summary_rows = dataset_summary(run_a)
    write_csv(freeze_dir / "FINAL_DATASET_TREE_SUMMARY.csv", summary_rows)

    limitations = [
        {
            "limitation_id": "L1",
            "scope": "all datasets",
            "limitation": "All retained trajectories are Truth Level 1 structural candidates; no Level 2 or Level 3 validation is available.",
            "required_wording": "Describe graph-derived structural progression, not proven lineage or biological time.",
        },
        {
            "limitation_id": "L2",
            "scope": "root discovery",
            "limitation": "The all-seven run consumes precomputed selected-root tables rather than rerunning AMCP root discovery end to end.",
            "required_wording": "Treat root discovery and downstream tree construction as separately versioned stages.",
        },
        {
            "limitation_id": "L3",
            "scope": "multi-root generalization",
            "limitation": "Only xenium_breast retains multiple final roots in the current real-data series.",
            "required_wording": "State that root cardinality is data-adaptive; do not claim multi-root structure in every dataset.",
        },
        {
            "limitation_id": "L4",
            "scope": "interaction refinement",
            "limitation": "Selected real-data outputs show zero topology-changing interaction-refinement fraction.",
            "required_wording": "Do not claim real-data topology rewiring without a separate ablation result.",
        },
        {
            "limitation_id": "L5",
            "scope": "xenium_melanoma and xenium_pancreatic",
            "limitation": "One root-attachment edge was retained by the conservative anchor-bridge rule in each dataset.",
            "required_wording": "Mark the bridge edge in structural audit figures and avoid treating it as independently validated biology.",
        },
        {
            "limitation_id": "L6",
            "scope": "GSE193460",
            "limitation": "No valid final trajectory met the frozen minimum structural support.",
            "required_wording": "Report as an abstention/insufficient-support case.",
        },
    ]
    write_csv(freeze_dir / "FINAL_LIMITATIONS_REGISTER.csv", limitations)

    all_identical = all(bool(row["identical"]) for row in comparison_rows)
    replacements = sum(int(row["replacements_applied"]) for row in patch_rows)
    report_lines = [
        "# NicheForest v7.4.3.3 Final Tree Freeze Report",
        "",
        f"- Generated: `{now_iso()}`",
        f"- Accepted run: `{run_a}`",
        f"- Independent replicate: `{run_b}`",
        f"- Reproducibility: `{'PASS' if all_identical else 'FAIL'}`",
        f"- Scientific critical files identical across replicates: `{all_identical}`",
        f"- Metadata method-label replacements: `{replacements}`",
        f"- Frozen method label: `{NEW_METHOD}`",
        "",
        "## Final decision",
        "",
        "`TREE_METHOD_STATUS: FINAL_FROZEN`" if all_identical else "`TREE_METHOD_STATUS: NOT_FROZEN`",
        "",
        "The metadata correction did not rebuild or alter metacells, root assignments, memberships, pseudotime, truth-gate decisions, bridge decisions, or final tree edges.",
        "",
        "## Final dataset structures",
        "",
        "| Dataset | Status | Roots | Nodes | Edges | Bridge roots | Selected roots |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary_rows:
        report_lines.append(
            f"| {row['dataset']} | {row['status']} | {row['final_root_count']} | "
            f"{row['final_node_count']} | {row['final_edge_count']} | "
            f"{row['bridge_rescued_root_count']} | {row['selected_roots']} |"
        )
    report_lines.extend(
        [
            "",
            "## Mandatory interpretation boundary",
            "",
            "The frozen output supports reproducible structural trajectory candidates. It does not by itself establish developmental lineage, causal direction, biological time, or experimentally validated state transitions.",
            "",
        ]
    )
    (freeze_dir / "FINAL_METHOD_FREEZE_REPORT.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    decision = {
        "generated_at": now_iso(),
        "method": NEW_METHOD,
        "accepted_run": str(run_a),
        "replicate_run": str(run_b),
        "reproducibility_pass": all_identical,
        "critical_scientific_file_count": len(hash_rows),
        "metadata_replacements": replacements,
        "tree_method_status": "FINAL_FROZEN" if all_identical else "NOT_FROZEN",
        "next_stage": "BIOLOGICAL_ANNOTATION_AND_VISUALIZATION" if all_identical else "REPRODUCIBILITY_REPAIR",
    }
    (freeze_dir / "FINAL_GO_NO_GO_DECISION.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (freeze_dir / "FINAL_GO_NO_GO_DECISION.md").write_text(
        "# Final GO/NO-GO Decision\n\n"
        + ("**GO** — freeze v7.4.3.3 and proceed to annotation.\n" if all_identical else "**NO-GO** — do not proceed.\n")
        + "\nNo further tree-threshold tuning is authorized by this finalizer.\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument(
        "--accepted-run",
        default="outputs/tme_v7_4_3_3_anchor_bridge_all7",
    )
    parser.add_argument(
        "--replicate-run",
        default="outputs/tme_v7_4_3_3_anchor_bridge_all7_rep2",
    )
    parser.add_argument(
        "--repro-audit",
        default="outputs/tme_v7_4_3_3_reproducibility_audit",
    )
    parser.add_argument(
        "--freeze-dir",
        default="outputs/tme_v7_4_3_3_final_freeze",
    )
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    run_a = (project_root / args.accepted_run).resolve()
    run_b = (project_root / args.replicate_run).resolve()
    repro_dir = (project_root / args.repro_audit).resolve()
    freeze_dir = (project_root / args.freeze_dir).resolve()

    verify_repro_report(repro_dir)
    if not run_a.is_dir() or not run_b.is_dir():
        raise FileNotFoundError(f"Missing accepted/replicate run: {run_a} | {run_b}")

    comparison_rows = compare_runs(run_a, run_b)
    failed = [row for row in comparison_rows if not bool(row["identical"])]
    if failed:
        write_csv(freeze_dir / "REPLICATE_SCIENTIFIC_FILE_COMPARISON.csv", comparison_rows)
        raise RuntimeError(
            f"Critical scientific artifacts differ across replicates ({len(failed)} mismatches). "
            "Freeze aborted."
        )

    before_a = collect_critical_hashes(run_a)
    before_b = collect_critical_hashes(run_b)

    patch_rows = patch_locations(project_root, [run_a, run_b])

    after_a = collect_critical_hashes(run_a)
    after_b = collect_critical_hashes(run_b)
    if records_to_map(before_a) != records_to_map(after_a):
        raise RuntimeError("Scientific files changed in accepted run during metadata repair.")
    if records_to_map(before_b) != records_to_map(after_b):
        raise RuntimeError("Scientific files changed in replicate run during metadata repair.")

    # Ensure the stale source/output method label is absent from known metadata targets.
    remaining = []
    for row in patch_rows:
        path = Path(str(row["path"]))
        try:
            text, _ = read_text_preserve(path)
        except UnicodeDecodeError:
            continue
        if OLD_METHOD in text:
            remaining.append(str(path))
    if remaining:
        raise RuntimeError(f"Stale method label remains in: {remaining}")

    write_reports(freeze_dir, run_a, run_b, comparison_rows, after_a, patch_rows)

    print("[PASS] Reproducibility confirmed for all critical scientific artifacts.")
    print(f"[PASS] Method metadata corrected to: {NEW_METHOD}")
    print("[PASS] Scientific file hashes unchanged by metadata repair.")
    print(f"[REPORT] {freeze_dir}")
    print("TREE_METHOD_STATUS: FINAL_FROZEN")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
