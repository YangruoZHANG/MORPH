#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit V3.1 program availability in the three permitted real raw panels."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from annotate_truth_first_multicompartment_v3 import IDENTITY_PROGRAMS, STATE_PROGRAMS, load_expression
from annotate_truth_first_multicompartment_v3_1 import (
    DATASETS,
    IDENTITY_PROGRAM_CONFIG,
    STATE_PROGRAM_CONFIG,
    program_availability,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-root", default="outputs/truth_first_annotation_v3_1_multicompartment/marker_audit")
    args = parser.parse_args()
    project = Path(args.project_root).resolve()
    out = (project / args.output_root).resolve()
    out.mkdir(parents=True, exist_ok=True)
    programs = {
        **{f"identity::{k}": (v, {"min_available": 2, "desired_available": 3, "min_detected": 2, "gate_score": 0.18, "absolute_gate_score": 0.03}) for k, v in IDENTITY_PROGRAMS.items()},
        **{f"state::{k}": (v, STATE_PROGRAM_CONFIG[k]) for k, v in STATE_PROGRAMS.items()},
    }
    marker_rows, program_rows, gap_rows = [], [], []
    all_markers = set().union(*(markers for markers, _ in programs.values()))
    for dataset in DATASETS:
        expression = load_expression(project, dataset, [], all_markers)
        selected = set(expression["selected_genes"])
        for program, (markers, config) in programs.items():
            available = sorted(markers & selected)
            detected = sorted(g for g in available if expression["mc_detected"].get(g, 0) > 0)
            status, cap = program_availability(len(available), len(detected), config)
            for gene in sorted(markers):
                present = gene in selected
                n_mc = int(expression["mc_detected"].get(gene, 0)) if present else 0
                marker_rows.append({
                    "dataset": dataset, "program": program, "marker_gene": gene,
                    "gene_present": present, "n_cells_detected": int(round(expression["cell_fraction"].get(gene, 0.0) * expression["n_cells"])) if present else 0,
                    "detected_cell_fraction": float(expression["cell_fraction"].get(gene, 0.0)) if present else 0.0,
                    "n_metacells_detected": n_mc,
                    "detected_metacell_fraction": float(n_mc / expression["n_metacells"]) if expression["n_metacells"] else 0.0,
                    "usable_for_annotation": bool(present and n_mc > 0),
                    "reason": "usable" if present and n_mc > 0 else ("missing_from_raw_panel" if not present else "present_but_not_detected"),
                })
            record = {
                "dataset": dataset, "program": program,
                "n_registry_markers": len(markers), "n_available_markers": len(available),
                "n_detected_markers": len(detected),
                "available_marker_fraction": float(len(available) / len(markers)) if markers else 0.0,
                "program_availability_status": status, "program_confidence_cap": cap,
                "available_markers": ";".join(available), "detected_markers": ";".join(detected),
                "raw_h5ad_used": True, "static_marker_fallback": False,
                "n_cells": expression["n_cells"], "n_metacells": expression["n_metacells"],
            }
            program_rows.append(record)
            if status != "USABLE":
                gap_rows.append({**record, "recommended_action": "exclude" if status in {"UNAVAILABLE", "INSUFFICIENT_PANEL"} else "confidence capped at medium"})
    marker_df = pd.DataFrame(marker_rows)
    program_df = pd.DataFrame(program_rows)
    gap_df = pd.DataFrame(gap_rows)
    marker_df.to_csv(out / "MARKER_AVAILABILITY_BY_DATASET_V3_1.csv", index=False, encoding="utf-8-sig")
    program_df.to_csv(out / "MARKER_PROGRAM_COVERAGE_V3_1.csv", index=False, encoding="utf-8-sig")
    gap_df.to_csv(out / "MARKER_PANEL_GAPS_V3_1.csv", index=False, encoding="utf-8-sig")
    lines = [
        "# Marker availability audit — V3.1", "",
        "This audit reads each permitted dataset's real `raw_cells.h5ad` and current mapping. No static marker fallback is used. Missing genes reduce availability; they are never negative evidence.", "",
        "| Dataset | Programs | UNAVAILABLE | INSUFFICIENT_PANEL | LIMITED_PANEL | USABLE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for dataset, group in program_df.groupby("dataset", sort=False):
        counts = group.program_availability_status.value_counts()
        lines.append(f"| {dataset} | {len(group)} | {counts.get('UNAVAILABLE', 0)} | {counts.get('INSUFFICIENT_PANEL', 0)} | {counts.get('LIMITED_PANEL', 0)} | {counts.get('USABLE', 0)} |")
    lines += ["", "One available marker is `INSUFFICIENT_PANEL`; it is excluded from ranking and cannot yield high confidence. Program-specific requirements are defined in the V3.1 registry."]
    (out / "MARKER_AUDIT_REPORT_V3_1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
