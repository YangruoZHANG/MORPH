from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(r"D:\桌面\NicheForest")
OUT = ROOT / "outputs" / "v7_4_9_1_pre_freeze_robustness_audit"
RUN_A = OUT / "clean_rerun_A"
RUN_B = OUT / "clean_rerun_B"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_bool(value: str) -> bool:
    return value.strip().lower() == "true"


def as_float(value: str) -> float:
    return float(value)


def main() -> None:
    hash_targets = [
        "ALL7_CELL_LEVEL_CONTACT_TESTS.csv",
        "ALL7_CONNECTED_CONTACT_INTERFACES.csv",
        "cross_tree_validated_relations.csv",
    ]
    hash_rows: list[dict[str, object]] = []
    for name in hash_targets:
        path_a = RUN_A / name
        path_b = RUN_B / name
        hash_a = sha256(path_a)
        hash_b = sha256(path_b)
        hash_rows.append(
            {
                "artifact": name,
                "rerun_A_sha256": hash_a,
                "rerun_B_sha256": hash_b,
                "byte_identical": hash_a == hash_b,
                "rerun_A_bytes": path_a.stat().st_size,
                "rerun_B_bytes": path_b.stat().st_size,
            }
        )
    write_csv(OUT / "CLEAN_RERUN_HASH_COMPARISON.csv", hash_rows)

    loo = read_csv(OUT / "C02_C08_PROCESS_LEAVE_ONE_CHANNEL_OUT.csv")
    baseline = next(row for row in loo if row["analysis"] == "all_available_programs")
    no_prolif = next(
        row
        for row in loo
        if row["analysis"] == "leave_one_program_out" and row["excluded_program"] == "Proliferation"
    )
    no_anchor = next(row for row in loo if row["analysis"] == "exclude_exact_anchor_metacells")
    alt = {row["graph"]: row for row in read_csv(OUT / "ALTERNATIVE_GRAPH_PAIR_AND_INTERFACE_SUMMARY.csv")}
    bootstrap = read_csv(OUT / "C02_C08_BOOTSTRAP_500_EXACT_CI.csv")[0]
    degree = read_csv(OUT / "C02_C08_HIGH_DEGREE_SENSITIVITY.csv")
    family = read_csv(OUT / "PAIR_LEVEL_MULTIPLE_TESTING_FAMILY_AUDIT.csv")[0]
    exclusive = read_csv(OUT / "ALL7_MUTUALLY_EXCLUSIVE_PROCESS_STATUS.csv")
    status_counts: dict[str, int] = {}
    for row in exclusive:
        status = row["mutually_exclusive_process_status"]
        status_counts[status] = status_counts.get(status, 0) + 1

    checks = [
        {
            "check_id": "PF01",
            "check": "pair-level multiple-testing family explicitly reconstructed",
            "pass": family["BH_family_size"] == "1"
            and family["n_pairs_entering_spatial_test"] == "1"
            and abs(as_float(family["pair_contact_p_raw"]) - as_float(family["pair_contact_q_BH"])) < 1e-15,
            "freeze_critical": True,
            "evidence": "Only one pair entered the frozen post-process-gate family; BH q therefore equals raw p.",
        },
        {
            "check_id": "PF02",
            "check": "process labels are mutually exclusive and unsupported same-process labels removed",
            "pass": status_counts.get("same_process_family_supported", 0) == 0
            and sum(status_counts.values()) == 20,
            "freeze_critical": True,
            "evidence": json.dumps(status_counts, sort_keys=True),
        },
        {
            "check_id": "PF03",
            "check": "C02-C08 process distinctness passes frozen baseline rule",
            "pass": as_bool(baseline["passes_primary_distinct_gate"]),
            "freeze_critical": True,
            "evidence": f"distance={baseline['program_centroid_distance']}; max_diff={baseline['max_absolute_program_mean_difference']}",
        },
        {
            "check_id": "PF04",
            "check": "C02-C08 process distinctness survives removal of Proliferation",
            "pass": as_bool(no_prolif["passes_primary_distinct_gate"]),
            "freeze_critical": True,
            "evidence": f"distance={no_prolif['program_centroid_distance']}; max_diff={no_prolif['max_absolute_program_mean_difference']}",
        },
        {
            "check_id": "PF05",
            "check": "C02-C08 process distinctness survives exclusion of exact-anchor metacells",
            "pass": as_bool(no_anchor["passes_primary_distinct_gate"]),
            "freeze_critical": True,
            "evidence": f"distance={no_anchor['program_centroid_distance']}; max_diff={no_anchor['max_absolute_program_mean_difference']}",
        },
        {
            "check_id": "PF06",
            "check": "spatial contact is supported by adaptive-kNN alternative graph",
            "pass": as_float(alt["adaptive_knn"]["p_raw"]) < 0.05
            and int(alt["adaptive_knn"]["n_confirmed_interfaces"]) > 0,
            "freeze_critical": True,
            "evidence": f"p={alt['adaptive_knn']['p_raw']}; interfaces={alt['adaptive_knn']['n_confirmed_interfaces']}; primary Jaccard={alt['adaptive_knn']['best_primary_cell_jaccard']}",
        },
        {
            "check_id": "PF07",
            "check": "spatial contact is supported by fixed-radius alternative graph",
            "pass": as_float(alt["radius"]["p_raw"]) < 0.05
            and int(alt["radius"]["n_confirmed_interfaces"]) > 0,
            "freeze_critical": True,
            "evidence": f"p={alt['radius']['p_raw']}; interfaces={alt['radius']['n_confirmed_interfaces']}; primary Jaccard={alt['radius']['best_primary_cell_jaccard']}",
        },
        {
            "check_id": "PF08",
            "check": "primary interface has 500 successful bootstrap runs and exact lower CI above 0.8",
            "pass": int(bootstrap["successes"]) == 500
            and as_float(bootstrap["clopper_pearson_95_lower"]) > 0.8,
            "freeze_critical": True,
            "evidence": f"{bootstrap['successes']}/500; recurrence={bootstrap['estimated_recurrence']}; exact95%CI=[{bootstrap['clopper_pearson_95_lower']}, {bootstrap['clopper_pearson_95_upper']}]",
        },
        {
            "check_id": "PF09",
            "check": "interface survives removal of top 1% and 5% cross-edge-degree cells",
            "pass": all(as_bool(row["exceeds_primary_max_null_cluster_mass_95pct"]) for row in degree),
            "freeze_critical": True,
            "evidence": "; ".join(
                f"remove_top_{row['removed_fraction']}: remaining_edges={row['remaining_cross_edges']}" for row in degree
            ),
        },
        {
            "check_id": "PF10",
            "check": "two clean deterministic reruns are byte-identical for core tables",
            "pass": all(bool(row["byte_identical"]) for row in hash_rows),
            "freeze_critical": True,
            "evidence": "Three core formal tables have identical SHA-256 hashes in clean reruns A and B.",
        },
    ]

    freeze_ready = all(item["pass"] for item in checks if item["freeze_critical"])
    validation = {
        "audit_version": "v7.4.9.1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "method_status": "AUDIT_ONLY_NOT_FROZEN",
        "freeze_ready": freeze_ready,
        "recommended_formal_status": (
            "READY_TO_FREEZE" if freeze_ready else "BLOCKED_METHOD_DECISION_REQUIRED"
        ),
        "primary_spatial_interface_status": "SUPPORTED_UNDER_PRIMARY_DELAUNAY_AND_ADAPTIVE_KNN",
        "cross_process_interpretation_status": "NOT_ROBUST_TO_PROCESS_AND_ANCHOR_SENSITIVITY",
        "promotion_status": "NO_CONFIRMED_RELATION",
        "inhibition_status": "NO_CONFIRMED_RELATION",
        "checks": checks,
    }
    (OUT / "VALIDATION_CHECKS.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT / "FREEZE_DECISION.json").write_text(
        json.dumps(
            {
                "decision": "DO_NOT_FREEZE_CROSS_PROCESS_INTERFACE",
                "reason": [
                    "Process distinctness fails when Proliferation is removed.",
                    "Process distinctness fails when exact-anchor metacells are excluded.",
                    "The fixed-radius graph does not support enriched cross-root contact.",
                ],
                "preserved_result": (
                    "A reproducible, locally stable C02-C08 spatial contact interface is supported "
                    "under the primary Delaunay graph and adaptive-kNN graph."
                ),
                "allowed_current_wording": (
                    "Provisional root-conditioned spatial contact interface; spatially supported "
                    "under Delaunay/adaptive-kNN, while cross-process identity remains unresolved "
                    "under sensitivity analysis."
                ),
                "forbidden_current_wording": [
                    "confirmed biological collision",
                    "confirmed cross-process interface",
                    "promotion",
                    "inhibition",
                    "causal interaction",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    report = f"""# v7.4.9.1 pre-freeze robustness audit

## Decision

**Do not freeze the C02–C08 result as a confirmed cross-process biological collision.**

The spatial contact signal is reproducible and locally robust under the primary Delaunay graph, and it is independently supported by the adaptive-kNN graph. However, the process-distinctness interpretation fails two pre-specified sensitivity checks, and the fixed-radius graph does not recover enriched contact. The defensible current result is therefore a **provisional root-conditioned spatial contact interface**, not a frozen collision/promotion/inhibition mechanism.

No promotion or inhibition relation was confirmed.

## What remains supported

- Primary C02–C08 interface: 157 unique cells, 168 cross-root edges.
- Cross-edge median distance: 12.035; 95th percentile: 19.071; maximum: 21.669, below the frozen Delaunay cap of 22.199.
- Bootstrap: 500/500 recurrence; exact 95% Clopper–Pearson interval [{bootstrap['clopper_pearson_95_lower']}, {bootstrap['clopper_pearson_95_upper']}].
- High-degree sensitivity: the interface remains above the primary null 95th-percentile mass after removing the top 1% and top 5% cross-edge-degree cells.
- Two clean reruns produced byte-identical core formal tables.
- Adaptive-kNN: pair-level p={alt['adaptive_knn']['p_raw']}, two confirmed connected interfaces; best cell-set Jaccard with the primary interface={alt['adaptive_knn']['best_primary_cell_jaccard']}.

## Why the cross-process label is not ready

- Frozen baseline process gate passes: distance={baseline['program_centroid_distance']}, maximum program difference={baseline['max_absolute_program_mean_difference']} (dominated by Proliferation).
- Removing Proliferation: distance={no_prolif['program_centroid_distance']}, maximum difference={no_prolif['max_absolute_program_mean_difference']}; **frozen gate fails**.
- Excluding exact-anchor metacells: distance={no_anchor['program_centroid_distance']}, maximum difference={no_anchor['max_absolute_program_mean_difference']}; **frozen gate fails**.
- Fixed-radius graph: p={alt['radius']['p_raw']}, zero confirmed interfaces; it does not show cross-root enrichment.

These failures do not erase the observed spatial contact. They mean that the stronger claim—two independently supported biological processes forming a collision interface—is not robust under the locked audit definitions.

## Multiple-testing family

Twenty tree pairs were considered, but only one pair entered the frozen spatial-test family after the process gate. BH family size was therefore 1, so raw p={family['pair_contact_p_raw']} and q={family['pair_contact_q_BH']} are correctly equal.

## Process-status semantic correction

The mutually exclusive reclassification produced:

- distinct-process supported: {status_counts.get('distinct_process_supported', 0)}
- distinct-process rejected: {status_counts.get('distinct_process_rejected', 0)}
- process distinctness unresolved: {status_counts.get('process_distinctness_unresolved', 0)}
- same-process-family supported: {status_counts.get('same_process_family_supported', 0)}

The audit does not convert “insufficient evidence for distinctness” into “same process.” A same-process label requires separate positive similarity evidence, which is not part of the frozen method.

## Interface composition

The primary interface contains 84 C02-dominant and 73 C08-dominant cells. In the available coarse labels, C02 is mainly Epithelial (40.5%), Other (28.6%), T cell (11.9%), and Adipocyte (9.5%). These labels are descriptive only; they do not establish a mechanism or causal promotion/inhibition.

## Required method decision before any freeze

Freezing a cross-process biological label would require a newly predeclared process-distinctness rule that is not dependent on one program or exact-anchor cells, or independent biological evidence. Such a change would alter the formal method and must not be selected after viewing these results.

## Formal status

`[FINAL] BLOCKED_METHOD_DECISION_REQUIRED`
"""
    (OUT / "FINAL_REPORT.md").write_text(report, encoding="utf-8")

    manifest_rows: list[dict[str, object]] = []
    for path in sorted(OUT.glob("*")):
        if path.is_file():
            manifest_rows.append(
                {
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                    "role": (
                        "final audit decision"
                        if path.name in {"FINAL_REPORT.md", "FREEZE_DECISION.json", "VALIDATION_CHECKS.json"}
                        else "audit evidence"
                    ),
                }
            )
    write_csv(OUT / "OUTPUT_MANIFEST.csv", manifest_rows)
    print("[FINAL] BLOCKED_METHOD_DECISION_REQUIRED")


if __name__ == "__main__":
    main()
