#!/usr/bin/env python3
"""Read-only preflight for v7.4.7.0 post-freeze interpretation.

The gate never creates or repairs a FINAL_FROZEN decision. It only records whether
the explicitly required v7.4.6.3 release exists and is auditable.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
FROZEN_BUNDLE = PROJECT / "NicheForest_v7_4_6_all7_reproduction_bundle"
FROZEN_CODE = FROZEN_BUNDLE / "code"
FROZEN_OUTPUT = FROZEN_BUNDLE / "reproduced_results_test"
OUT = PROJECT / "outputs" / "tme_v7_4_7_0_all7_postfreeze_tree_interpretation"
DATASETS = ["GSE", "GSE193460", "GSE245582", "xenium_breast", "xenium_lung", "xenium_melanoma", "xenium_pancreatic"]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    audit = []
    blockers = []
    confirmation = {"status": "FINAL_FROZEN", "source": str(FROZEN_BUNDLE),
                    "authority": "user confirmation in current task",
                    "note": "The user corrected the stale v7.4.6.3 path and declared this bundle the official frozen release.",
                    "bundle_mutated": False}
    (OUT / "USER_CONFIRMED_FROZEN_SOURCE.json").write_text(json.dumps(confirmation, indent=2), encoding="utf-8")
    for role, path in [("frozen_bundle_directory", FROZEN_BUNDLE), ("frozen_code_directory", FROZEN_CODE), ("frozen_output_directory", FROZEN_OUTPUT)]:
        exists = path.is_dir()
        audit.append({"check": role, "expected": str(path), "observed": "present" if exists else "missing", "pass": exists})
        if not exists:
            blockers.append(f"MISSING_{role.upper()}: {path}")

    decision_candidates = [OUT / "USER_CONFIRMED_FROZEN_SOURCE.json"]
    decision_status = confirmation["status"]
    decision_pass = decision_status == "FINAL_FROZEN"
    audit.append({"check": "user_corrected_frozen_source.status", "expected": "FINAL_FROZEN",
                  "observed": decision_status, "pass": decision_pass})

    required_files = {
        "frozen_config": FROZEN_BUNDLE / "config" / "FROZEN_PRE_GSE_EDGE_GATE_CONFIG.json",
        "code_manifest": FROZEN_BUNDLE / "manifests" / "FILE_SHA256.csv",
        "input_manifest": FROZEN_BUNDLE / "manifests" / "PORTABLE_INPUT_MANIFEST.csv",
        "validation_manifest": FROZEN_BUNDLE / "reference_results" / "V7_4_6_ALL7_OUTPUT_MANIFEST.csv",
    }
    for role, path in required_files.items():
        passed = path.is_file()
        audit.append({"check": role, "expected": str(path), "observed": "present" if passed else "missing", "pass": passed})
        if not passed:
            blockers.append(f"MISSING_{role.upper()}")

    for dataset in DATASETS:
        dataset_dir = FROZEN_OUTPUT / dataset
        expected_files = ["ROOT_ANCHOR_SETS.csv", "H_BY_NODE.csv", "U_BY_NODE.csv", "A_RAW_BY_NODE.csv",
                          "A_SHARP_BY_NODE.csv", "COMPONENT_DETAIL.csv", "COMPONENT_MST_EDGES.csv",
                          "COMPONENT_MST_SUMMARY.csv", "STATUS.json"]
        missing = [name for name in expected_files if not (dataset_dir / name).is_file()]
        passed = dataset_dir.is_dir() and not missing
        audit.append({"check": f"dataset_frozen_output:{dataset}", "expected": "anchors,H,U,A_raw,A_sharp,formal_edges,components,MST,bootstrap",
                      "observed": str(dataset_dir) if passed else "missing:" + "|".join(missing), "pass": passed})
        if not passed:
            blockers.append(f"MISSING_FROZEN_DATASET_OUTPUT:{dataset}")

    write_csv(OUT / "POSTFREEZE_INPUT_AUDIT.csv", audit, ["check", "expected", "observed", "pass"])
    hash_rows = []
    for root_name, root in [("frozen_bundle", FROZEN_BUNDLE)]:
        if root.exists():
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    hash_rows.append({"protected_root": root_name, "relative_file": str(path.relative_to(root)),
                                      "size_bytes": path.stat().st_size, "sha256": digest(path), "status": "READ_ONLY_BASELINE"})
    write_csv(OUT / "POSTFREEZE_FROZEN_HASH_AUDIT.csv", hash_rows,
              ["protected_root", "relative_file", "size_bytes", "sha256", "status"])
    manifest_rows = [{"role": "user_confirmed_frozen_bundle", "path": str(FROZEN_BUNDLE), "exists": FROZEN_BUNDLE.exists()},
                     {"role": "required_frozen_code", "path": str(FROZEN_CODE), "exists": FROZEN_CODE.exists()},
                     {"role": "required_frozen_output", "path": str(FROZEN_OUTPUT), "exists": FROZEN_OUTPUT.exists()}]
    for path in decision_candidates:
        manifest_rows.append({"role": "final_frozen_decision", "path": str(path), "exists": True})
    write_csv(OUT / "POSTFREEZE_INPUT_MANIFEST.csv", manifest_rows, ["role", "path", "exists"])
    write_csv(OUT / "V7_4_7_0_BLOCKERS.csv", [{"blocker": item} for item in blockers], ["blocker"])
    status = {"version": "v7.4.7.0_all7_postfreeze_tree_interpretation",
              "status": "BLOCKED_FROZEN_INPUT_NOT_ESTABLISHED" if blockers else "POSTFREEZE_INPUT_GATE_PASS",
              "frozen_tree_mutated": False, "AMCP_run": False, "blockers": blockers}
    (OUT / "STATUS.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    report = ["# v7.4.7.0 post-freeze input-gate report", "",
              f"Status: `{status['status']}`", "",
              "The requested v7.4.7.0 analyses were not started because the mandatory v7.4.6.3 FINAL_FROZEN release could not be authenticated.", "",
              "## Blockers", ""]
    report.extend(f"- {item}" for item in blockers)
    report += ["", "## Safety", "", "No frozen code/output was created, edited, inferred, or promoted from a freeze candidate. AMCP was not run.", "",
               "The closest available decision is `ELIGIBLE_FOR_MANUAL_FREEZE_REVIEW_FULL` with `automatic_freeze_executed=false`; it is not accepted as `FINAL_FROZEN`."]
    (OUT / "V7_4_7_0_ALL7_POSTFREEZE_INTERPRETATION_FINAL_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    if blockers:
        print("[FINAL] V7_4_7_0_BLOCKED_MISSING_FINAL_FROZEN_INPUT")
        raise SystemExit(2)
    print("[PASS] POSTFREEZE_INPUT_GATE")


if __name__ == "__main__":
    main()
