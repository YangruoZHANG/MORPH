#!/usr/bin/env python3
"""Strict, scope-correct validation for the frozen BASE_ONLY GSE rebuild."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOTS = ("C08", "C48", "C47", "C29")
TOL = 1e-12


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def snapshot(project: Path, excluded: set[Path]) -> pd.DataFrame:
    rows = []
    for directory in sorted((project / "outputs").glob("tme_*")):
        if not directory.is_dir() or directory.resolve() in excluded:
            continue
        for file in sorted(p for p in directory.rglob("*") if p.is_file()):
            rows.append({"protected_output": directory.name, "relative_file": str(file.relative_to(directory)), "sha256": sha(file)})
    return pd.DataFrame(rows)


def core_hashes(directory: Path) -> dict[str, str]:
    names = ["GSE_STRUCTURE_SUPPORT_BY_NODE.csv", "GSE_V7_4_5_2_CANDIDATE_EDGE_AUDIT.csv",
             "GSE_V7_4_5_2_COMPONENT_AUDIT.csv", "GSE_V7_4_5_2_COMPONENT_MST_EDGES.csv",
             "GSE_V7_4_5_2_COMPONENT_MST_SUMMARY.csv", "GSE_V7_4_5_2_ROOT_PAIR_STRUCTURE_AUDIT.csv"]
    return {name: sha(directory / name) for name in names}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=Path("."))
    ap.add_argument("--structure-output", type=Path, default=Path("outputs") / "tme_v7_4_5_2_2_gse_frozen_base_only_structure_rebuild")
    ap.add_argument("--output-root", type=Path, default=Path("outputs") / "tme_v7_4_5_3_2_gse_base_only_strict_validation")
    ap.add_argument("--rerun-output", type=Path, default=Path("outputs") / "tme_v7_4_5_2_2b_gse_base_only_reproducibility_rerun")
    args = ap.parse_args(); project = args.project_root.resolve()
    structure = args.structure_output if args.structure_output.is_absolute() else project / args.structure_output
    out = args.output_root if args.output_root.is_absolute() else project / args.output_root
    rerun = args.rerun_output if args.rerun_output.is_absolute() else project / args.rerun_output
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite: {out}")
    if rerun.exists() and any(rerun.iterdir()):
        raise FileExistsError(f"Refusing to overwrite reproducibility rerun: {rerun}")
    config_binding = json.loads((structure / "FROZEN_PRE_GSE_CONFIG_BINDING.json").read_text(encoding="utf-8"))
    config = project / config_binding["frozen_config"]
    if not config.exists() or sha(config) != config_binding["frozen_config_sha256"]:
        raise RuntimeError("frozen configuration binding/hash mismatch")
    decision = json.loads(config.read_text(encoding="utf-8"))
    if decision.get("selected_rule") != "BASE_ONLY" or decision.get("GSE_viewed_for_selection") is not False:
        raise RuntimeError("strict validation scope is not BASE_ONLY after pre-GSE freeze")
    out.mkdir(parents=True, exist_ok=True)
    excluded = {out.resolve(), rerun.resolve()}
    before = snapshot(project, excluded); before.to_csv(out / "PROTECTED_OUTPUT_HASH_BEFORE.csv", index=False)

    audit = pd.read_csv(structure / "GSE_V7_4_5_2_CANDIDATE_EDGE_AUDIT.csv")
    expected = audit.trajectory_edge_eligible.astype(bool) & (audit.source_membership > TOL) & (audit.target_membership > TOL)
    predicate = pd.DataFrame({"checked_rows": [len(audit)], "base_only_predicate_exact": [(expected.to_numpy() == audit.passes_edge_evidence.astype(bool).to_numpy()).all()],
                              "added_hard_gate_columns_applied": [False], "direction_can_fail_edge": [False]})
    predicate.to_csv(out / "BASE_ONLY_PREDICATE_SCOPE_AUDIT.csv", index=False)
    if not bool(predicate.base_only_predicate_exact.iloc[0]):
        raise RuntimeError("edge predicate differs from frozen BASE_ONLY config")
    components = pd.read_csv(structure / "GSE_V7_4_5_2_COMPONENT_AUDIT.csv")
    formal = components.loc[components.graph_stage == "formal_U"].copy()
    component_check = formal.groupby("root_cluster", as_index=False).agg(
        n_components=("component_id", "count"), n_nodes=("n_nodes", "sum"), n_mst_edges=("n_nodes", lambda x: int(sum(v - 1 for v in x))),
        mst_invariants_pass=("mst_invariant", "all"), all_components_preserved=("detached_status", lambda x: bool((x == "preserved_component").all())))
    component_check.to_csv(out / "BASE_ONLY_COMPONENT_MST_STRICT_AUDIT.csv", index=False)
    if set(component_check.root_cluster) != set(ROOTS) or not component_check.mst_invariants_pass.all() or not component_check.all_components_preserved.all():
        raise RuntimeError("component/MST strict audit failed")

    runner = project / "algorithm" / "run_tme_v7_4_5_2_2_gse_frozen_base_only_structure_rebuild.py"
    subprocess.run([sys.executable, str(runner), "--project-root", str(project), "--output-root", str(rerun)], check=True)
    primary_hashes, rerun_hashes = core_hashes(structure), core_hashes(rerun)
    reproducibility = pd.DataFrame({"relative_file": list(primary_hashes), "primary_sha256": list(primary_hashes.values()),
                                    "rerun_sha256": [rerun_hashes[k] for k in primary_hashes]})
    reproducibility["identical"] = reproducibility.primary_sha256 == reproducibility.rerun_sha256
    reproducibility.to_csv(out / "BASE_ONLY_DETERMINISTIC_RERUN_AUDIT.csv", index=False)
    if not reproducibility.identical.all():
        raise RuntimeError("deterministic BASE_ONLY rerun mismatch")
    scope = {"selected_rule": "BASE_ONLY", "five_formal_gate_ablations_required": False,
             "reason": "synthetic held-out calibration did not support an added evidence gate",
             "not_performed": ["CMI hard gate", "stability hard gate", "similarity hard gate", "cost hard gate", "direction hard gate"],
             "validation_performed": ["frozen-config hash binding", "exact predicate audit", "component/MST invariant", "deterministic fresh rerun", "protected-output hash audit"]}
    (out / "STRICT_VALIDATION_SCOPE.json").write_text(json.dumps(scope, indent=2), encoding="utf-8")
    after = snapshot(project, excluded); after.to_csv(out / "PROTECTED_OUTPUT_HASH_AFTER.csv", index=False)
    comparison = before.merge(after, on=["protected_output", "relative_file"], how="outer", suffixes=("_before", "_after"), indicator=True)
    comparison["unchanged"] = (comparison._merge == "both") & (comparison.sha256_before == comparison.sha256_after)
    comparison.to_csv(out / "PROTECTED_OUTPUT_HASH_COMPARISON.csv", index=False)
    if not comparison.unchanged.all():
        raise RuntimeError("protected historical output changed")
    report = ["# GSE v7.4.5.3.2 strict BASE_ONLY validation", "", "Strict validation passed within the frozen, supported scope.", "",
              f"Frozen config SHA-256: `{config_binding['frozen_config_sha256']}`.", "", "No five-gate ablation was performed: the held-out synthetic calibration selected `BASE_ONLY`.", "",
              "The isolated rerun matched all six core structure artifacts byte-for-byte; all formal-U components were preserved and their MST invariants passed."]
    (out / "GSE_V7_4_5_3_2_FINAL_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("[PASS] FROZEN_CONFIG_HASH_BOUND")
    print("[PASS] BASE_ONLY_PREDICATE_EXACT")
    print("[PASS] COMPONENTS_AND_MST_INVARIANTS_PASS")
    print("[PASS] DETERMINISTIC_RERUN_IDENTICAL")
    print("[PASS] NO_UNSUPPORTED_FIVE_GATE_ABLATION")
    print("[PASS] PROTECTED_OUTPUTS_UNCHANGED")
    print("[FINAL] GSE_V7_4_5_3_2_BASE_ONLY_STRICT_VALIDATION_PASS")


if __name__ == "__main__":
    main()
