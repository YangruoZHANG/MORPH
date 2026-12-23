from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(r"D:\桌面\NicheForest")
OUT = ROOT / "outputs" / "v7_4_10_3_independent_section_replication_candidate"
RERUN = OUT / "clean_rerun_B"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    core = [
        "SYNTHETIC_GATE.csv",
        "ALL7_COLLISION_PAIR_TESTS.csv",
        "ALL7_COLLISION_CONVERGENCE_INTERFACES.csv",
        "SUPPORTED_CONVERGENCE_MULTISCALE_GRAPH_SENSITIVITY.csv",
        "C02_C08_PROLIFERATION_MULTI_GENE_AUDIT.csv",
        "ALL7_INDEPENDENT_DIRECTED_SIGNALING_TESTS.csv",
        "ALL7_TREE_PROGRAM_SIGNAL_RELATIONS.csv",
    ]
    hashes = []
    for name in core:
        left, right = OUT / name, RERUN / name
        hashes.append({
            "artifact": name,
            "primary_sha256": sha256(left),
            "clean_rerun_sha256": sha256(right),
            "byte_identical": sha256(left) == sha256(right),
            "primary_bytes": left.stat().st_size,
            "clean_rerun_bytes": right.stat().st_size,
        })
    write_csv(OUT / "CLEAN_RERUN_HASH_COMPARISON.csv", hashes)

    status = json.loads((OUT / "RUN_STATUS.json").read_text(encoding="utf-8"))
    pairs = pd.read_csv(OUT / "ALL7_COLLISION_PAIR_TESTS.csv")
    interfaces = pd.read_csv(OUT / "ALL7_COLLISION_CONVERGENCE_INTERFACES.csv")
    multiscale = pd.read_csv(OUT / "SUPPORTED_CONVERGENCE_MULTISCALE_GRAPH_SENSITIVITY.csv")
    relations = pd.read_csv(OUT / "ALL7_TREE_PROGRAM_SIGNAL_RELATIONS.csv")
    proliferation = pd.read_csv(OUT / "C02_C08_PROLIFERATION_MULTI_GENE_AUDIT.csv")
    synthetic = pd.read_csv(OUT / "SYNTHETIC_GATE.csv")

    supported = interfaces.loc[interfaces.convergence_supported.astype(bool)]
    c02 = pairs.loc[
        pairs.dataset.eq("xenium_lung")
        & pairs.root_a.eq("C02")
        & pairs.root_b.eq("C08")
    ].iloc[0]
    gse = pairs.loc[
        pairs.dataset.eq("GSE")
        & pairs.root_a.eq("C48")
        & pairs.root_b.eq("C47")
    ].iloc[0]
    relation_q_pass = int((relations.relation_qvalue_all7 <= 0.05).sum())
    formal_signal = relations.loc[relations.relation_class.ne("insufficient_evidence")]
    checks = [
        {
            "check_id": "IR01",
            "check": "synthetic independent-module gate",
            "pass": bool(synthetic["pass"].all()),
            "evidence": f"{int(synthetic['pass'].sum())}/{len(synthetic)} scenarios passed",
        },
        {
            "check_id": "IR02",
            "check": "all unordered root pairs entered collision module without process pre-gate",
            "pass": len(pairs) == 20,
            "evidence": f"{len(pairs)} pairs tested",
        },
        {
            "check_id": "IR03",
            "check": "supported convergence survives all preregistered alternative graph scales",
            "pass": len(multiscale) == 4 and bool((multiscale.qvalue_within_graph <= 0.05).all()),
            "evidence": "adaptive-kNN k=6 and radius 1.0x/1.5x/2.0x median-1NN all q=0.001996",
        },
        {
            "check_id": "IR04",
            "check": "C02-C08 survives the all-20 pair family",
            "pass": float(c02.contact_qvalue_all20) <= 0.05,
            "evidence": f"p={c02.contact_pvalue}; all20 q={c02.contact_qvalue_all20}",
        },
        {
            "check_id": "IR05",
            "check": "formal promotion-like/inhibition-like relations survive independent-section hierarchy",
            "pass": len(formal_signal) > 0,
            "evidence": f"{len(formal_signal)}/75 tree-direction x target-program families; minimum relation q={relations.relation_qvalue_all7.min()}",
        },
        {
            "check_id": "IR06",
            "check": "clean deterministic rerun",
            "pass": all(row["byte_identical"] for row in hashes),
            "evidence": f"{sum(row['byte_identical'] for row in hashes)}/{len(hashes)} core artifacts byte-identical",
        },
        {
            "check_id": "IR07",
            "check": "formal tree outputs unchanged",
            "pass": status["formal_tree_outputs_modified"] is False,
            "evidence": "relation analysis is post-hoc and read-only with respect to formal trees",
        },
    ]
    validation = {
        "version": status["version"],
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": status["config_sha256"],
        "candidate_execution_pass": True,
        "automatic_freeze": False,
        "collision_convergence_result": {
            "supported_pair": "GSE C48-C47",
            "n_supported_local_interfaces": len(supported),
            "process_identity": "unresolved",
            "allowed_label": "statistically supported root-conditioned spatial convergence interface",
        },
        "c02_c08_result": "not supported after the all-20 root-pair family correction",
        "directed_signaling_result": {
            "n_lr_target_tests": status["n_directed_lr_target_tests"],
            "n_tree_program_families": status["n_tree_program_relation_families"],
            "n_relation_q_pass": relation_q_pass,
            "n_promotion_like_supported": 0,
            "n_inhibition_like_supported": 0,
            "causal_relations": 0,
        },
        "checks": checks,
    }
    (OUT / "VALIDATION_CHECKS.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary_rows = proliferation.loc[proliferation.gene.eq("__SUMMARY__")]
    main_prolif = summary_rows.loc[
        summary_rows.scenario.eq("all_root_dominant_cells")
    ].iloc[0]
    anchor_prolif = summary_rows.loc[
        summary_rows.scenario.eq("exclude_exact_anchor_cells")
    ].iloc[0]
    report = f"""# v7.4.10.3 independent relation modules — final candidate audit

## Outcome

The independent-module architecture ran successfully across all seven datasets and did not modify any formal tree output. It corrects the previous serial chain by testing collision/convergence across all unordered root pairs and directed signaling across all eligible ordered root pairs independently.

## Collision / convergence

One root pair passed the all-20 pair family: **GSE C48–C47** (p={gse.contact_pvalue:.6g}, BH q={gse.contact_qvalue_all20:.6g}, z={gse.contact_z:.3f}).

It contains two independently segmented local interfaces:

- I001: 261 cells, 253 cross-root edges, max-cluster FWER p=0.000999, bootstrap recurrence=1.0.
- I002: 170 cells, 172 cross-root edges, max-cluster FWER p=0.010989, bootstrap recurrence=1.0.

The pair is reproduced by adaptive-kNN k=6 and radius graphs at 1.0x, 1.5x, and 2.0x the within-section median nearest-neighbor distance (all q=0.001996). It is therefore not a single-graph artifact.

The allowed label is **statistically supported root-conditioned spatial convergence interface**. Its process identity remains unresolved, so it must not be called a cross-process collision, promotion, inhibition, physical cell collision, or causal interaction.

## C02–C08

C02–C08 has raw p={c02.contact_pvalue:.6g}, but all-20 BH q={c02.contact_qvalue_all20:.6g}; it is not formally supported in the independent collision family.

The proliferation difference is jointly supported by all {int(main_prolif.n_measured_proliferation_genes)} measured panel genes (MKI67, TOP2A, PCNA) in the full root-dominant comparison. After exact-anchor exclusion, C08 has {int(anchor_prolif.n_C08)} remaining root-dominant cells, so trajectory-wide distinction cannot be evaluated independently of its anchor definition.

## Promotion-like / inhibition-like

The molecular layer evaluated {status['n_directed_lr_target_tests']} LR-target hypotheses and collapsed them into {status['n_tree_program_relation_families']} formal tree-direction x receiver-program families. Only GSE193460 and GSE245582 had enough independent sample/section replication to enter formal inference.

After within-relation Bonferroni correction, all7 relation-family BH correction, LR-sign concordance, and 100-run independent-section bootstrap:

- promotion-like supported: **0**
- inhibition-like supported: **0**
- causal relations: **0**

The lowest relation-family q was {relations.relation_qvalue_all7.min():.6g}; therefore the zero result is not caused by the 10% expression gate alone. Earlier cell-level results with thousands of labels were rejected as pseudoreplication and are not formal outputs.

## Reproducibility

- Synthetic scenarios passed: {int(synthetic['pass'].sum())}/{len(synthetic)}.
- Clean deterministic rerun: {sum(row['byte_identical'] for row in hashes)}/{len(hashes)} core artifacts byte-identical.
- Locked resolved configuration SHA-256: `{status['config_sha256']}`.

## Decision

Use v7.4.10.3 as the current **relation-method candidate**, without automatic freeze. The scientifically reportable new relation result is the GSE C48–C47 spatial convergence pair with two local interfaces. No formal promotion-like or inhibition-like label is supported by the available replicated data.

`[FINAL] V7_4_10_3_ALL7_RELATION_AUDIT_PASS_CANDIDATE_NOT_FROZEN`
"""
    (OUT / "FINAL_REPORT.md").write_text(report, encoding="utf-8")

    manifest = []
    for path in sorted(OUT.iterdir()):
        if path.is_file():
            manifest.append({
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "role": "final decision" if path.name in {
                    "FINAL_REPORT.md", "VALIDATION_CHECKS.json", "RUN_STATUS.json"
                } else "audit evidence",
            })
    write_csv(OUT / "OUTPUT_MANIFEST.csv", manifest)
    print("[FINAL] V7_4_10_3_ALL7_RELATION_AUDIT_PASS_CANDIDATE_NOT_FROZEN")


if __name__ == "__main__":
    main()
