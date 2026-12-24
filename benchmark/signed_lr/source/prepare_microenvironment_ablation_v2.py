#!/usr/bin/env python3
"""Create the frozen 290-case manifest for the v2 microenvironment ablation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


V2 = Path(__file__).resolve().parent.parent
CONDITIONS = {"pm2": 50, "im2": 50, "pc2": 30, "ic2": 30, "cn2": 50, "cn3": 50, "co2": 30}
PATH_FIELDS = [
    "cells_csv", "expression_csv", "truth_csv", "spatial_truth_csv",
    "programs_json", "lr_csv", "signed_tsv",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    frames = []
    source_hashes = {}
    for shard in range(4):
        path = V2 / f"formal_input_v2_s{shard}" / "manifest.csv"
        source_hashes[f"s{shard}"] = sha256(path)
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        for field in PATH_FIELDS:
            frame[field] = frame[field].map(
                lambda value, parent=path.parent: str((parent / value).resolve()) if value else ""
            )
        frames.append(frame)
    all_cases = pd.concat(frames, ignore_index=True)
    selected = all_cases[all_cases.condition.isin(CONDITIONS)].copy()
    selected = selected.sort_values(["condition", "seed", "case_id"], kind="stable")
    counts = selected.groupby("condition").size().to_dict()
    if counts != CONDITIONS:
        raise RuntimeError(f"Unexpected condition counts: {counts}; expected {CONDITIONS}")
    if selected.case_id.duplicated().any() or len(selected) != 290:
        raise RuntimeError("Ablation manifest must contain 290 unique cases")

    output_dir = V2 / "microenvironment_ablation_v2"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "manifest_290.csv"
    selected.to_csv(manifest, index=False)
    lock = {
        "version": "v2-supplementary-microenvironment-ablation",
        "status": "LOCKED_BEFORE_ABLATION_INFERENCE",
        "date": "2026-11-26",
        "n_cases": len(selected),
        "conditions": CONDITIONS,
        "variants": [
            "full", "no_local_neighborhood", "no_receptor_gating", "no_nuisance_adjustment"
        ],
        "full_source": "reuse frozen formal CMI-E v2 predictions",
        "ablated_sources": "rerun identical cases with one component removed",
        "threshold_retuning_allowed": False,
        "source_manifest_sha256": source_hashes,
        "manifest_sha256": sha256(manifest),
        "runner_sha256": sha256(Path(__file__).parent / "run_microenvironment_ablation_v2.py"),
    }
    (output_dir / "DESIGN_LOCK.json").write_text(
        json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote {manifest} with {len(selected)} frozen cases")


if __name__ == "__main__":
    main()
