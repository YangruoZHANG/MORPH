#!/usr/bin/env python3
"""Run CMI-E v2 inference with evidence-tier propagation and no scoring."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
V2 = HERE.parent
PROJECT = V2.parent
BENCHMARK = PROJECT / "MORPH_CMI_E_Simulation_Benchmark"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def patch_evidence_tier(runner):
    """Propagate replicated functional evidence into the frozen R2 weight."""
    original_loader = runner.load_source

    def patched_loader(path: Path, name: str):
        module = original_loader(path, name)
        if path.name != runner.V780:
            return module
        original_relations = module.relations

        def relations_v2(project: Path, gate: dict):
            relations = original_relations(project, gate)
            functional = pd.read_csv(
                project
                / "outputs"
                / "v7_6_1_signed_spatial_functional_relation_reconstruction"
                / "ALL7_SIGNED_FUNCTIONAL_RELATIONS.csv"
            )
            for index, relation in relations.iterrows():
                if relation["relation_type"] not in {"promotion_like", "inhibition_like"}:
                    continue
                if not relation["root_A"] or not relation["root_B"]:
                    continue
                match = functional.loc[
                    functional.source_root.astype(str).eq(str(relation["root_A"]))
                    & functional.receiver_root.astype(str).eq(str(relation["root_B"]))
                    & functional.receiver_target_program.astype(str).eq(str(relation["program"]))
                    & functional.dominant_effect_sign.astype(str).eq(str(relation["relation_type"]))
                ]
                if match.empty:
                    continue
                evidence = match.sort_values(
                    ["relation_family_q_all7", "sign_concordance_q_all7"],
                    kind="stable",
                ).iloc[0]
                supported = str(evidence.functional_relation_status).endswith("_supported")
                if not supported:
                    level = "R0"
                # This upstream label is assigned only after the formal
                # multi-sample minimum-group checks have passed.  The
                # relation-family table retains the label but not the
                # lower-level n_independent_sections column.
                elif str(evidence.evaluation_design).startswith(
                    "biological_sample_grouped_OOF"
                ):
                    level = "R2"
                else:
                    level = "R1"
                relations.at[index, "confidence_level"] = level
                weight = float(gate["weights"][level])
                weighted = float(relation["raw_score"]) * weight
                relations.at[index, "confidence_weight"] = weight
                relations.at[index, "weighted_score"] = weighted
                relations.at[index, "candidate_status"] = (
                    "eligible_inferred_candidate"
                    if weighted >= float(gate["minimum_weighted_relation_score"])
                    else "below_candidate_threshold"
                )
            return relations

        module.relations = relations_v2
        return module

    runner.load_source = patched_loader
    return runner


def load_runner():
    sys.path.insert(0, str(BENCHMARK))
    runner = load_module(BENCHMARK / "run_benchmark.py", "cmie_v2_runner")
    return patch_evidence_tier(runner)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Output must be new or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    runner = load_runner()
    cases = runner.load_spec(manifest)
    statuses, predictions = [], []
    started = time.time()
    summary = {
        "version": "v2-development",
        "change": "propagate replicated functional evidence to frozen R2 weight",
        "mode": "inference_only_no_scoring",
        "complete": False,
        "manifest": str(manifest),
        "manifest_sha256": sha256(manifest),
        "runner_sha256": sha256(Path(__file__)),
        "python": sys.version,
        "platform": platform.platform(),
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "scipy", "pandas", "networkx", "anndata", "h5py", "tabulate"]
        },
    }

    for case in cases:
        case_id = case["case_id"]
        runner.DS = "GSE193460" if case["design_mode"] == "multi_sample" else "xenium_breast"
        case_output = output / "cases" / case_id
        work = case_output / "_temporary_input_project"
        case_output.mkdir(parents=True, exist_ok=True)
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        case_start = time.time()
        try:
            metadata = runner.prepare_case(case, work)
            frame = runner.run_formal(case, work, case_output, metadata)
            predictions.append(frame)
            statuses.append(
                {
                    "case_id": case_id,
                    "scenario": case["scenario"],
                    "seed": case["seed"],
                    "status": "COMPLETE",
                    "n_predictions": len(frame),
                    "elapsed_seconds": time.time() - case_start,
                }
            )
            print(f"[V2_INFERENCE_OK] {case_id}: {len(frame)} ordered pairs", flush=True)
        except Exception as exc:
            statuses.append(
                {
                    "case_id": case_id,
                    "scenario": case["scenario"],
                    "seed": case["seed"],
                    "status": "FAILED",
                    "error": str(exc),
                    "elapsed_seconds": time.time() - case_start,
                }
            )
            (case_output / "error_traceback.txt").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
            print(f"[V2_INFERENCE_FAILED] {case_id}: {exc}", file=sys.stderr, flush=True)
        finally:
            if work.exists() and not args.keep_work:
                shutil.rmtree(work)

    status_frame = pd.DataFrame(statuses)
    status_frame.to_csv(output / "inference_status.csv", index=False)
    complete = len(statuses) == len(cases) and all(row["status"] == "COMPLETE" for row in statuses)
    if predictions:
        pd.concat(predictions, ignore_index=True).to_csv(output / "raw_pair_predictions.csv", index=False)
    summary.update(
        {
            "complete": complete,
            "n_cases": len(cases),
            "n_complete": sum(row["status"] == "COMPLETE" for row in statuses),
            "elapsed_seconds": time.time() - started,
            "note": "Development raw inference only; no scoring code called.",
        }
    )
    (output / "INFERENCE_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())

