#!/usr/bin/env python3
"""Run a predeclared five-arm CMI-E ablation on a balanced formal subset.

Full and no-environment outputs are reused from the frozen formal experiment.
This runner computes only the two missing algorithmic arms; no-CMI-E is a
deterministic zero-call baseline created by summarize_ablation.py.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
ABC = HERE.parent / "cross_tree_relations"
DATA = ABC / "abc_experiments" / "data"
CODE = HERE / "code"
RESULTS = HERE / "results"


def selected_cases() -> pd.DataFrame:
    frames = []
    specifications = {
        "A": ["environment", "effect_level", "sign_config"],
        "B": ["scenario", "effect_level"],
    }
    for experiment, strata in specifications.items():
        manifest = pd.read_csv(DATA / experiment / "formal" / "seed_manifest.csv")
        # The first protocol replicate in each complete stratum is fixed before
        # looking at any ablation output (A: 24 cases; B: 18 cases).
        selected = (
            manifest.sort_values(strata + ["replicate", "case_id"])
            .groupby(strata, as_index=False, sort=True)
            .head(1)
            .copy()
        )
        selected.insert(0, "ablation_experiment", experiment)
        frames.append(selected)
    return pd.concat(frames, ignore_index=True, sort=False)


def run_command(command: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(command, text=True, capture_output=True)
    log.write_text(
        "COMMAND: " + subprocess.list2cmdline(command) + "\n\nSTDOUT\n" +
        completed.stdout + "\nSTDERR\n" + completed.stderr,
        encoding="utf-8",
    )
    if completed.returncode:
        raise subprocess.CalledProcessError(completed.returncode, command)


def run_case(record: dict[str, object], arm: str, permutations: int) -> dict[str, object]:
    experiment = str(record["ablation_experiment"])
    case_id = str(record["case_id"])
    seed = int(record["seed"])
    case = DATA / experiment / "formal" / case_id
    out = RESULTS / experiment / case_id / arm
    status = out / "ABLATION_STATUS.json"
    expected = {"arm": arm, "case_id": case_id, "seed": seed, "permutations": permutations}
    if status.exists():
        old = json.loads(status.read_text(encoding="utf-8"))
        if old.get("complete") and all(old.get(k) == v for k, v in expected.items()):
            return {**expected, "state": "reused"}
    flags = {
        "no_local_microenvironment": ["--disable-local-microenvironment"],
        "no_spatially_restricted_null": ["--disable-spatially-restricted-null"],
    }[arm]
    common = [
        sys.executable, str(CODE / "run_phase_b_multichannel_detector_ablation.py"),
        "--run-dir", str(case), "--phase-a-dir", str(case / "phase_a"),
        "--program-catalog", str(case / "PROGRAM_CATALOG.csv"),
        "--dataset", case_id, "--seed", str(seed), "--permutations", str(permutations),
        "--primary-significance", "conjunctive",
        "--collision-environment-trust-min", "0.30",
        "--competition-scope", "event-local", "--q-cutoff", "0.15",
        "--effect-cutoff", "0.10", "--raw-effect-cutoff", "0.15",
        "--minimum-oof-gain", "-0.10", *flags,
    ]
    scale065 = out / "scale065"
    scale080 = out / "scale080"
    run_command(common + ["--output", str(scale065), "--primary-contact-support", "0.65"], out / "logs" / "scale065.log")
    run_command(common + ["--output", str(scale080), "--primary-contact-support", "0.80"], out / "logs" / "scale080.log")
    run_command([
        sys.executable, str(CODE / "run_phase_b_multiscale_consensus_v1.py"),
        "--scale065-dir", str(scale065), "--scale080-dir", str(scale080),
        "--output", str(out / "consensus"),
    ], out / "logs" / "consensus.log")
    status.write_text(json.dumps({**expected, "complete": True, "finished_epoch": time.time()}, indent=2), encoding="utf-8")
    return {**expected, "state": "completed"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--permutations", type=int, default=399)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    manifest = selected_cases()
    manifest.to_csv(HERE / "ABLATION_CASE_MANIFEST.csv", index=False)
    tasks = [
        (row._asdict(), arm, args.permutations)
        for row in manifest.itertuples(index=False)
        for arm in ("no_local_microenvironment", "no_spatially_restricted_null")
    ]
    records = []
    failures = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case, *task): task for task in tasks}
        for future in cf.as_completed(futures):
            task = futures[future]
            try:
                record = future.result()
                records.append(record)
                print(f"[{len(records)}/{len(tasks)}] {record['case_id']} {record['arm']} {record['state']}", flush=True)
            except Exception as exc:
                failures.append({"case_id": task[0]["case_id"], "arm": task[1], "error": repr(exc)})
                print(f"FAILED {task[0]['case_id']} {task[1]}: {exc!r}", flush=True)
    (HERE / "RUN_STATUS.json").write_text(json.dumps({
        "complete": not failures, "permutations": args.permutations,
        "n_cases": int(len(manifest)), "n_algorithmic_runs": len(tasks),
        "n_finished": len(records), "failures": failures,
    }, indent=2), encoding="utf-8")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
