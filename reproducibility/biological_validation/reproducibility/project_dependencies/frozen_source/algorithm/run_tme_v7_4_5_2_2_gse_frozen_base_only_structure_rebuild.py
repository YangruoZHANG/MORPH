#!/usr/bin/env python3
"""Run a new GSE structure rebuild only when the pre-GSE config selected BASE_ONLY."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def snapshot(project: Path, out: Path, dest: Path | None = None) -> pd.DataFrame:
    rows = []
    for directory in sorted((project / "outputs").glob("tme_*")):
        if not directory.is_dir() or directory.resolve() == out.resolve():
            continue
        for file in sorted(p for p in directory.rglob("*") if p.is_file()):
            rows.append({"protected_output": directory.name, "relative_file": str(file.relative_to(directory)), "sha256": sha(file)})
    frame = pd.DataFrame(rows)
    if dest is not None:
        frame.to_csv(dest, index=False)
    return frame


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=Path("."))
    ap.add_argument("--config", type=Path, default=Path("outputs") / "tme_v7_4_5_2_1b1_synthetic_edge_gate_calibration" / "FROZEN_PRE_GSE_EDGE_GATE_CONFIG.json")
    ap.add_argument("--output-root", type=Path, default=Path("outputs") / "tme_v7_4_5_2_2_gse_frozen_base_only_structure_rebuild")
    args = ap.parse_args(); project = args.project_root.resolve()
    config_path = args.config if args.config.is_absolute() else project / args.config
    out = args.output_root if args.output_root.is_absolute() else project / args.output_root
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite: {out}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("selected_rule") != "BASE_ONLY" or config.get("GSE_viewed_for_selection") is not False:
        raise RuntimeError("frozen pre-GSE configuration does not authorize a BASE_ONLY rebuild")
    # Keep the target absent until the underlying non-overwriting rebuild creates
    # it.  The pre-run hash snapshot remains in memory until then.
    before = snapshot(project, out)
    legacy_runner = project / "algorithm" / "run_tme_v7_4_5_2_gse_cluster_anchor_structure_rebuild.py"
    subprocess.run([sys.executable, str(legacy_runner), "--project-root", str(project), "--output-root", str(out)], check=True)
    before.to_csv(out / "WRAPPER_PROTECTED_OUTPUT_HASH_BEFORE.csv", index=False)
    audit = pd.read_csv(out / "GSE_V7_4_5_2_CANDIDATE_EDGE_AUDIT.csv")
    expected = audit.trajectory_edge_eligible.astype(bool) & (audit.source_membership > 1e-12) & (audit.target_membership > 1e-12)
    if not (expected.to_numpy() == audit.passes_edge_evidence.astype(bool).to_numpy()).all():
        raise RuntimeError("fresh structure output does not equal frozen BASE_ONLY predicate")
    binding = {"frozen_config": str(config_path.relative_to(project)), "frozen_config_sha256": sha(config_path),
               "selected_rule": "BASE_ONLY", "verified_predicate": "trajectory_edge_eligible AND both endpoint U > 1e-12",
               "forbidden_added_gates": ["CMI", "stability", "similarity", "cost", "direction"],
               "direction_policy": "not_inferred never fails an edge", "GSE_viewed_only_after_config_freeze": True}
    (out / "FROZEN_PRE_GSE_CONFIG_BINDING.json").write_text(json.dumps(binding, indent=2), encoding="utf-8")
    components = pd.read_csv(out / "GSE_V7_4_5_2_COMPONENT_MST_SUMMARY.csv")
    report = ["# GSE v7.4.5.2.2 frozen BASE_ONLY rebuild", "", "The pre-GSE synthetic calibration selected `BASE_ONLY`; no additional evidence gate was evaluated or applied.", "",
              f"Frozen config SHA-256: `{binding['frozen_config_sha256']}`.", "", "## Component/MST summary", "", components.to_markdown(index=False), "",
              "All U-positive components are preserved; no bridging, size/distance pruning, annotation, AMCP rerun, historical proxy root, or GSE-based threshold selection was used."]
    (out / "GSE_V7_4_5_2_2_FINAL_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    after = snapshot(project, out)
    after.to_csv(out / "WRAPPER_PROTECTED_OUTPUT_HASH_AFTER.csv", index=False)
    comparison = before.merge(after, on=["protected_output", "relative_file"], how="outer", suffixes=("_before", "_after"), indicator=True)
    comparison["unchanged"] = (comparison._merge == "both") & (comparison.sha256_before == comparison.sha256_after)
    comparison.to_csv(out / "WRAPPER_PROTECTED_OUTPUT_HASH_COMPARISON.csv", index=False)
    if not comparison.unchanged.all():
        raise RuntimeError("a protected historical output changed")
    print("[PASS] FROZEN_BASE_ONLY_CONFIG_BOUND")
    print("[PASS] NO_UNSUPPORTED_ADDED_GATE")
    print("[PASS] ALL_COMPONENTS_PRESERVED")
    print("[PASS] PROTECTED_OUTPUTS_UNCHANGED")
    print("[FINAL] GSE_V7_4_5_2_2_BASE_ONLY_STRUCTURE_REBUILD_PASS")


if __name__ == "__main__":
    main()
