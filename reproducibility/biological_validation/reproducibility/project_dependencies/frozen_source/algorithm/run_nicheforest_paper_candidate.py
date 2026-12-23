#!/usr/bin/env python3
"""Run the frozen NicheForest paper-candidate stages on a prepared synthetic case."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
DEV = REPO / "algorithm" / "experimental" / "final_tree_method_development"
CATALOG = DEV / "SYNTHETIC_RELATION_PROGRAM_CATALOG_V1.csv"


def execute(command: list[str], log: list[str]) -> None:
    process = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
    log.extend(["COMMAND " + " ".join(command), process.stdout, process.stderr])
    if process.returncode:
        raise RuntimeError(process.stderr[-4000:])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--permutations", type=int, default=399)
    parser.add_argument("--run-oracle-audit", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    phase_a = output / "phase_a"
    scale65 = output / "phase_b_scale065"
    scale80 = output / "phase_b_scale080"
    relation = output / "phase_b_consensus"
    phase_c = output / "phase_c_oracle_audit"
    phase_d = output / "phase_d"
    ablation = output / "stage_ablation"
    status_path = run / "TOPOLOGY_DEV_CASE_STATUS.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    seed = args.seed if args.seed is not None else int(status.get("seed", 0)) + 2_000_003
    log: list[str] = []
    execute([
        sys.executable, str(DEV / "run_phase_a_case_v7_state_constrained_fine.py"),
        "--run-dir", str(run), "--dataset", args.dataset,
        "--run-label", f"{args.dataset}_paper_candidate",
        "--output", str(phase_a), "--production-only",
    ], log)
    for support, destination in ((0.65, scale65), (0.80, scale80)):
        execute([
            sys.executable, str(DEV / "run_phase_b_multichannel_detector_v6.py"),
            "--run-dir", str(run), "--dataset", args.dataset,
            "--phase-a-dir", str(phase_a), "--program-catalog", str(CATALOG),
            "--output", str(destination), "--permutations", str(args.permutations),
            "--seed", str(seed), "--primary-significance", "conjunctive",
            "--collision-environment-trust-min", "0.30",
            "--competition-scope", "event-local",
            "--primary-contact-support", str(support),
        ], log)
    execute([
        sys.executable, str(DEV / "run_phase_b_multiscale_consensus_v1.py"),
        "--scale065-dir", str(scale65), "--scale080-dir", str(scale80),
        "--output", str(relation),
    ], log)
    if args.run_oracle_audit:
        execute([
            sys.executable, str(DEV / "run_phase_c_oracle_refinement_v6.py"),
            "--run-dir", str(run), "--dataset", args.dataset,
            "--phase-a-dir", str(phase_a), "--output", str(phase_c),
        ], log)
    execute([
        sys.executable, str(DEV / "run_phase_d_inferred_refinement_v3.py"),
        "--run-dir", str(run), "--dataset", args.dataset,
        "--phase-a-dir", str(phase_a), "--relation-dir", str(relation),
        "--program-catalog", str(CATALOG), "--output", str(phase_d),
    ], log)
    execute([
        sys.executable, str(DEV / "run_phase_d_stage_ablation_v1.py"),
        "--run-dir", str(run), "--dataset", args.dataset,
        "--phase-a-dir", str(phase_a), "--phase-d-dir", str(phase_d),
        "--relation-dir", str(relation), "--output", str(ablation),
    ], log)
    (output / "EXACT_COMMANDS.log").write_text("\n".join(log), encoding="utf-8")
    manifest = {
        "release": "NICHEFOREST_PAPER_CANDIDATE_V1",
        "dataset": args.dataset,
        "seed": seed,
        "permutations": args.permutations,
        "phase_a": "v7.1 state-constrained fine T0",
        "phase_b": "v7.1 dual-scale localized stability",
        "phase_d": "v10 promotion-only structural-transition safety gate",
        "paper_ready_status": "FAIL_PHASE_C_ORACLE_GATE",
        "complete": True,
    }
    (output / "RUN_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
