#!/usr/bin/env python3
"""Run one preregistered CMI-E v2 microenvironment ablation variant.

The frozen benchmark sources are never edited.  For M1/M2, the exact exposure
expression is replaced while the analysis module is loaded in memory.  For M3,
only the nuisance design matrix is replaced by an intercept.  All downstream
gates and the v2 evidence-tier propagation remain unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import time
import traceback
import types
from pathlib import Path

import numpy as np
import pandas as pd

# Some older anndata builds eagerly import their optional torch adapter.  This
# opt-in switch allows inference on environments where torch is absent/broken;
# CMI-E itself does not use torch.
if os.environ.get("CMIE_DISABLE_OPTIONAL_TORCH") == "1":
    sys.modules.setdefault("torch", None)

import run_inference_only_v2 as base


VARIANTS = (
    "full",
    "no_local_neighborhood",
    "no_receptor_gating",
    "no_nuisance_adjustment",
)

ORIGINAL_EXPOSURE = """                neighbor_ligand = adjacency @ (ligand * source_mask)
                source_degree = np.asarray(adjacency @ source_mask.astype(float)).ravel()
                exposure = (neighbor_ligand / np.maximum(source_degree, 1.0) * receptor)[receiver_ids]
"""

NO_LOCAL_EXPOSURE = """                source_sections = cells.loc[source_mask, \"_section\"].astype(str)
                section_ligand = pd.Series(
                    ligand[source_mask], index=source_sections.to_numpy()
                ).groupby(level=0, sort=False).mean()
                receiver_sections_for_exposure = cells.loc[
                    receiver_ids, \"_section\"
                ].astype(str)
                exposure = (
                    receiver_sections_for_exposure.map(section_ligand)
                    .fillna(0.0)
                    .to_numpy(float)
                    * receptor[receiver_ids]
                )
"""

NO_RECEPTOR_EXPOSURE = """                neighbor_ligand = adjacency @ (ligand * source_mask)
                source_degree = np.asarray(adjacency @ source_mask.astype(float)).ravel()
                exposure = (neighbor_ligand / np.maximum(source_degree, 1.0))[receiver_ids]
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dependency_versions(names: list[str]) -> dict[str, str]:
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def load_modified_module(path: Path, name: str, replacement: str):
    source = path.read_text(encoding="utf-8")
    count = source.count(ORIGINAL_EXPOSURE)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly one frozen exposure block in {path}, found {count}"
        )
    source = source.replace(ORIGINAL_EXPOSURE, replacement)
    module = types.ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = ""
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def patch_variant(runner, variant: str):
    original_loader = runner.load_source

    def modify_analysis_module(path: Path, name: str, loader):
        if variant == "no_local_neighborhood":
            module = load_modified_module(path, name, NO_LOCAL_EXPOSURE)
        elif variant == "no_receptor_gating":
            module = load_modified_module(path, name, NO_RECEPTOR_EXPOSURE)
        else:
            module = loader(path, name)
        if variant == "no_nuisance_adjustment":
            def intercept_only_design(cells, ids, include_spatial_block_fixed_effect=True):
                del cells, include_spatial_block_fixed_effect
                return np.ones((len(ids), 1), dtype=float)

            module.design_matrix = intercept_only_design
        module._cmie_ablation_variant = variant
        return module

    def variant_loader(path: Path, name: str):
        path = Path(path)
        if path.name == runner.MODULE:
            module = modify_analysis_module(path, name, original_loader)
        else:
            module = original_loader(path, name)
        # run_formal loads the signed algorithm through runner.load_source, but
        # that algorithm later loads the analysis module through its own
        # load_module function.  Wrap that second loader as well; otherwise an
        # ablation would affect preflight only and leave inference unchanged.
        if path.name == runner.ALGO:
            algorithm_loader = module.load_module

            def ablation_aware_algorithm_loader(subpath: Path, subname: str):
                subpath = Path(subpath)
                if subpath.name == runner.MODULE:
                    return modify_analysis_module(subpath, subname, algorithm_loader)
                return algorithm_loader(subpath, subname)

            module.load_module = ablation_aware_algorithm_loader

            def context_only_signed_spatial(project, output, config, run_label):
                """Rebuild invariant functional contexts without rerunning permutations."""
                parent = module.load_module(
                    project / "algorithm" / "analysis" / runner.PARENT,
                    f"context_parent_{run_label}_{time.time_ns()}",
                )
                relation_module = module.load_module(
                    project / "algorithm" / "analysis" / runner.MODULE,
                    f"context_blocks_{run_label}_{time.time_ns()}",
                )
                contexts = {}
                for dataset in config["datasets"]:
                    _, roots, weights, lookup = parent.root_inputs(project, dataset)
                    cells, cell_weights = parent.load_cells(
                        project, dataset, roots, weights, lookup
                    )
                    group, group_kind, _ = module.assign_observation_group(
                        cells, dataset, config
                    )
                    cells["_observation_group"] = group.astype(str)
                    cells["_section"] = cells["_observation_group"]
                    cells = relation_module.add_spatial_blocks(cells)
                    edges, _, graph_audit = parent.delaunay_edges(cells, minimum_cells=4)
                    contexts[dataset] = {
                        "roots": roots,
                        "weights": weights,
                        "lookup": lookup,
                        "cells": cells,
                        "cell_weights": cell_weights,
                        "edges": edges,
                        "graph_audit": graph_audit,
                        "group_kind": group_kind,
                    }
                frozen_spatial_path = project / "_frozen_spatial_relations.csv"
                if not frozen_spatial_path.exists():
                    raise RuntimeError("Missing frozen spatial relations for context-only run")
                frozen_spatial = pd.read_csv(frozen_spatial_path)
                return frozen_spatial, pd.DataFrame(), contexts

            module.run_signed_spatial = context_only_signed_spatial
        return module

    runner.load_source = variant_loader
    return runner


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--keep-work", action="store_true")
    parser.add_argument(
        "--work-root", type=Path,
        help="Optional short temporary-work root (recommended on Windows).",
    )
    args = parser.parse_args()

    manifest = args.manifest.resolve()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Output must be new or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    work_root = args.work_root.resolve() if args.work_root else None
    if work_root is not None:
        work_root.mkdir(parents=True, exist_ok=True)

    runner = patch_variant(base.load_runner(), args.variant)
    cases = runner.load_spec(manifest)
    statuses, predictions = [], []
    started = time.time()
    summary = {
        "version": "v2-supplementary-microenvironment-ablation",
        "variant": args.variant,
        "mode": "inference_only_no_scoring",
        "complete": False,
        "manifest": str(manifest),
        "manifest_sha256": sha256(manifest),
        "runner_sha256": sha256(Path(__file__)),
        "frozen_inference_runner_sha256": sha256(base.HERE / "run_inference_only_v2.py"),
        "python": sys.version,
        "platform": platform.platform(),
        "dependencies": dependency_versions(
            ["numpy", "scipy", "pandas", "networkx", "anndata", "h5py", "tabulate"]
        ),
    }

    def frozen_spatial_for(case_id: str) -> Path:
        candidates = [base.V2 / "r2" / "cases" / case_id / "spatial_relations.csv"]
        candidates.extend(
            base.V2 / f"formal_results_v2_s{shard}" / "cases" / case_id / "spatial_relations.csv"
            for shard in range(4)
        )
        found = [path for path in candidates if path.exists()]
        if len(found) != 1:
            raise RuntimeError(f"Expected one frozen spatial file for {case_id}, found {found}")
        return found[0]

    for case in cases:
        case_id = case["case_id"]
        runner.DS = "GSE193460" if case["design_mode"] == "multi_sample" else "xenium_breast"
        case_output = output / "cases" / case_id
        work = (work_root / case_id) if work_root is not None else (case_output / "_temporary_input_project")
        case_output.mkdir(parents=True, exist_ok=True)
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        case_start = time.time()
        try:
            metadata = runner.prepare_case(case, work)
            shutil.copy2(
                frozen_spatial_for(case_id), work / "_frozen_spatial_relations.csv"
            )
            frame = runner.run_formal(case, work, case_output, metadata)
            frame.insert(3, "ablation_variant", args.variant)
            predictions.append(frame)
            statuses.append({
                "case_id": case_id,
                "scenario": case["scenario"],
                "seed": case["seed"],
                "variant": args.variant,
                "status": "COMPLETE",
                "n_predictions": len(frame),
                "elapsed_seconds": time.time() - case_start,
            })
            print(f"[ABLATION_OK] {args.variant} {case_id}: {len(frame)} ordered pairs", flush=True)
        except Exception as exc:
            statuses.append({
                "case_id": case_id,
                "scenario": case["scenario"],
                "seed": case["seed"],
                "variant": args.variant,
                "status": "FAILED",
                "error": str(exc),
                "elapsed_seconds": time.time() - case_start,
            })
            (case_output / "error_traceback.txt").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
            print(f"[ABLATION_FAILED] {args.variant} {case_id}: {exc}", file=sys.stderr, flush=True)
        finally:
            if work.exists() and not args.keep_work:
                shutil.rmtree(work)

    status_frame = pd.DataFrame(statuses)
    status_frame.to_csv(output / "inference_status.csv", index=False)
    complete = len(statuses) == len(cases) and all(
        row["status"] == "COMPLETE" for row in statuses
    )
    if predictions:
        pd.concat(predictions, ignore_index=True).to_csv(
            output / "raw_pair_predictions.csv", index=False
        )
    summary.update({
        "complete": complete,
        "n_cases": len(cases),
        "n_complete": sum(row["status"] == "COMPLETE" for row in statuses),
        "elapsed_seconds": time.time() - started,
        "note": "Supplementary ablation raw inference only; no threshold tuning or scoring.",
    })
    (output / "INFERENCE_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
