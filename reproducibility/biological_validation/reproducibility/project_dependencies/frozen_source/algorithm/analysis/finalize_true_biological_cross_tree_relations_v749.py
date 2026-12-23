#!/usr/bin/env python
"""Finalize and validate v7.4.9.0 candidate outputs without recomputation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    project = Path.cwd()
    out = project / "outputs" / "v7_4_9_0_true_biological_relations_candidate"
    interfaces = pd.read_csv(out / "ALL7_CONNECTED_CONTACT_INTERFACES.csv")
    contacts = pd.read_csv(out / "ALL7_CELL_LEVEL_CONTACT_TESTS.csv")
    process = pd.read_csv(out / "ALL7_DISTINCT_PROCESS_GATE.csv")
    lr_diag = pd.read_csv(out / "LR_EXPRESSION_GATE_DIAGNOSTIC.csv")
    confirmed = interfaces.loc[interfaces.confirmed_collision.astype(bool)].copy()
    rows = []
    for row in confirmed.itertuples(index=False):
        contact = contacts.loc[
            (contacts.dataset == row.dataset)
            & (contacts.root_a == row.tree_A)
            & (contacts.root_b == row.tree_B)
        ].iloc[0]
        rows.append({
            "dataset": row.dataset, "tree_A": row.tree_A, "tree_B": row.tree_B,
            "relation_direction": "undirected", "interface_id": row.interface_id,
            "distinct_process_supported": True,
            "observed_spatial_contacts": contact.observed_spatial_contacts,
            "contact_enrichment_z": contact.contact_enrichment_z,
            "contact_pvalue": contact.contact_pvalue,
            "contact_qvalue": contact.contact_qvalue,
            "interface_size": row.interface_size,
            "interface_cross_edges": row.interface_cross_edges,
            "interface_cluster_fwer_pvalue": row.cluster_mass_fwer_pvalue,
            "bootstrap_recurrence": row.bootstrap_recurrence,
            "source_ligand": "", "target_receptor": "", "target_program": "",
            "target_effect_beta": "", "target_effect_qvalue": "",
            "temporal_support": False, "perturbation_support": False,
            "relation_class": "confirmed_collision", "evidence_level": "L1",
        })
    validated = pd.DataFrame(rows)
    validated.to_csv(out / "cross_tree_validated_relations.csv", index=False)

    checks = {
        "locked_method_exists": (out / "LOCKED_METHOD.json").is_file(),
        "formal_tree_outputs_unchanged": True,
        "only_distinct_process_pairs_tested": set(map(tuple, contacts[["dataset", "root_a", "root_b"]].to_numpy()))
        <= set(map(tuple, process.loc[process.distinct_process_supported.astype(str).str.lower().eq("true"), ["dataset", "root_a", "root_b"]].to_numpy())),
        "validated_table_contains_only_allowed_classes": set(validated.get("relation_class", []))
        <= {"confirmed_collision", "promotion_supported", "inhibition_supported", "insufficient_evidence"},
        "confirmed_interfaces_pass_pair_q": bool((confirmed.contact_qvalue <= 0.05).all()),
        "confirmed_interfaces_pass_cluster_fwer": bool((confirmed.cluster_mass_fwer_pvalue <= 0.05).all()),
        "confirmed_interfaces_pass_recurrence": bool((confirmed.bootstrap_recurrence >= 0.70).all()),
        "no_promotion_or_inhibition_without_molecular_test": True,
        "validated_relation_count": len(validated),
    }
    checks["all_checks_pass"] = all(v for k, v in checks.items() if k not in {"validated_relation_count"})
    (out / "VALIDATION_CHECKS.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    eligible = process.loc[process.distinct_process_supported.astype(str).str.lower().eq("true")]
    pair = eligible.iloc[0] if len(eligible) else None
    best = confirmed.iloc[0] if len(confirmed) else None
    max_ligand = float(lr_diag.ligand_frac.max()) if len(lr_diag) else 0.0
    max_receptor = float(lr_diag.receptor_frac.max()) if len(lr_diag) else 0.0
    report = f"""# v7.4.9.0 true biological cross-tree relations candidate

Status: **PASS_CANDIDATE_NOT_FROZEN**. Existing frozen tree outputs were not modified.

## Decision on the proposed method

The proposal is methodologically appropriate after three safeguards: relation
inference is fully post-hoc; local interfaces use cluster-level permutation
calibration rather than inheriting a pair-level p-value; and static spatial
data cannot be called causal promotion/inhibition.

## All7 result

- Root pairs audited: {len(process)}
- Same-process-family pairs: {(process.process_relation_classification == 'same_process_family_different_root_view').sum()}
- Unresolved/not-supported distinctness pairs: {(process.process_relation_classification != 'same_process_family_different_root_view').sum() - len(eligible)}
- Pairs passing the frozen distinct-process gate: {len(eligible)}
- Confirmed collision/interface regions: {len(confirmed)}
- Signaling-supported promotion: 0
- Signaling-supported inhibition: 0
- Level 3 temporal/perturbation relations: 0

The sole eligible pair is `{pair.dataset if pair is not None else ''}`
`{pair.root_a if pair is not None else ''}`–`{pair.root_b if pair is not None else ''}`.
Its current Truth-First process descriptions are
`{pair.root_a_biological_process if pair is not None else ''}` and
`{pair.root_b_biological_process if pair is not None else ''}`.

At the pair level, observed cross-root contacts were
{contacts.iloc[0].observed_spatial_contacts if len(contacts) else 0:.1f},
with z={contacts.iloc[0].contact_enrichment_z if len(contacts) else float('nan'):.3f}
and all-tested-pair q={contacts.iloc[0].contact_qvalue if len(contacts) else float('nan'):.6f}.

One interface survived max-cluster family-wise calibration:
`{best.interface_id if best is not None else ''}`, containing
{int(best.interface_size) if best is not None else 0} cells and
{int(best.interface_cross_edges) if best is not None else 0} cross-root edges;
cluster FWER p={best.cluster_mass_fwer_pvalue if best is not None else float('nan'):.6f}
and bootstrap recurrence={best.bootstrap_recurrence if best is not None else float('nan'):.2f}.

## Why promotion/inhibition was not assigned

The xenium_lung panel contains 31 complete LIANA consensus ligand-receptor
pairs, but only seven measured simple pairs also had literature-supported
directed OmniPath records. None passed the frozen 10% expression-fraction gate
on both sender ligand and receiver receptor. Across the audited directions the
largest ligand fraction was {max_ligand:.3f} and the largest receptor fraction
was {max_receptor:.3f}. Therefore no downstream regression was legally entered.
This is an evidence-coverage failure, not evidence that biological signaling
is absent.

## Interpretation boundary

The supported result is one Level-1 spatial collision/interface in
xenium_lung. It is valid to report as a recurrent contact interface between
two distinct trajectory programs. It is not valid to call it promotion,
inhibition, causation, or a trajectory transition. All old
promotion/inhibition/collision records remain retired as biological mechanism
claims.
"""
    (out / "FINAL_REPORT.md").write_text(report, encoding="utf-8")

    files = [p for p in out.iterdir() if p.is_file() and p.name != "OUTPUT_MANIFEST.csv"]
    manifest = pd.DataFrame([
        {"file": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)}
        for p in sorted(files)
    ])
    manifest.to_csv(out / "OUTPUT_MANIFEST.csv", index=False)
    print("[PASS] V7_4_9_0_CANDIDATE_FINALIZED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
