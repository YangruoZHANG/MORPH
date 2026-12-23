#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Panel-aware marker availability audit for the three annotation datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from annotate_truth_first_multicompartment_v3 import IDENTITY_PROGRAMS, STATE_PROGRAMS, load_expression, load_cellmarker


DATASETS = ("GSE245582", "xenium_lung", "xenium_melanoma")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-root", default="outputs/truth_first_annotation_v3_multicompartment/marker_audit")
    args = parser.parse_args()
    project = Path(args.project_root).resolve()
    out = (project / args.output_root).resolve()
    out.mkdir(parents=True, exist_ok=True)
    programs = {**{f"identity::{k}": v for k, v in IDENTITY_PROGRAMS.items()}, **{f"functional_state::{k}": v for k, v in STATE_PROGRAMS.items()}}
    rows = []
    coverage_rows = []
    gap_rows = []
    for dataset in DATASETS:
        expression = load_expression(project, dataset, [], set().union(*programs.values()))
        present = set(expression["selected_genes"])
        for program, markers in programs.items():
            program_rows = []
            for gene in sorted(markers):
                gene_present = gene in present
                n_cells_detected = int(round(expression["cell_fraction"].get(gene, 0.0) * expression["n_cells"])) if gene_present else 0
                cell_fraction = float(expression["cell_fraction"].get(gene, 0.0)) if gene_present else 0.0
                n_mc_detected = int(expression["mc_detected"].get(gene, 0)) if gene_present else 0
                mc_fraction = float(n_mc_detected / expression["n_metacells"]) if expression["n_metacells"] else 0.0
                usable = bool(gene_present and n_cells_detected > 0 and n_mc_detected > 0)
                reason = "usable: present and detected in raw panel" if usable else ("missing_from_raw_panel" if not gene_present else "present_but_not_detected")
                row = {"dataset": dataset, "program": program, "marker_gene": gene, "gene_present": gene_present, "n_cells_detected": n_cells_detected, "detected_cell_fraction": cell_fraction, "n_metacells_detected": n_mc_detected, "detected_metacell_fraction": mc_fraction, "usable_for_annotation": usable, "reason": reason}
                rows.append(row)
                program_rows.append(row)
            present_count = sum(bool(r["gene_present"]) for r in program_rows)
            usable_count = sum(bool(r["usable_for_annotation"]) for r in program_rows)
            coverage = float(present_count / len(program_rows)) if program_rows else 0.0
            usable_fraction = float(usable_count / len(program_rows)) if program_rows else 0.0
            coverage_rows.append({"dataset": dataset, "program": program, "n_markers": len(program_rows), "n_genes_present": present_count, "panel_coverage_fraction": coverage, "n_usable_markers": usable_count, "usable_marker_fraction": usable_fraction, "raw_h5ad_used": True, "static_marker_fallback": False, "n_cells": expression["n_cells"], "n_metacells": expression["n_metacells"]})
            missing = [r["marker_gene"] for r in program_rows if not r["gene_present"]]
            low = [r["marker_gene"] for r in program_rows if r["gene_present"] and not r["usable_for_annotation"]]
            if missing or low:
                gap_rows.append({"dataset": dataset, "program": program, "missing_genes": ";".join(missing), "present_but_undetected_genes": ";".join(low), "panel_coverage_fraction": coverage, "usable_marker_fraction": usable_fraction, "gap_severity": "HIGH" if coverage < 0.4 else ("MEDIUM" if coverage < 0.7 else "LOW"), "recommended_action": "lower confidence and retain broad fallback; do not penalize absent genes as negative evidence"})
    marker_df = pd.DataFrame(rows)
    coverage_df = pd.DataFrame(coverage_rows)
    gaps_df = pd.DataFrame(gap_rows)
    marker_df.to_csv(out / "MARKER_AVAILABILITY_BY_DATASET.csv", index=False, encoding="utf-8-sig")
    coverage_df.to_csv(out / "MARKER_PROGRAM_COVERAGE.csv", index=False, encoding="utf-8-sig")
    gaps_df.to_csv(out / "MARKER_PANEL_GAPS.csv", index=False, encoding="utf-8-sig")
    registry = load_cellmarker(project / "data" / "标签" / "Cell_marker_Human.xlsx")
    lines = [
        "# Marker availability audit — v3 multi-compartment annotation",
        "",
        "The audit uses the real `raw_cells.h5ad`, the current cell-to-metacell mapping, and `Cell_marker_Human.xlsx`. A missing marker is not treated as negative lineage evidence; it reduces usable evidence and confidence.",
        "",
        f"CellMarker candidate labels loaded: {len(registry)}.",
        "",
        "## Dataset coverage",
        "",
        "| Dataset | Raw cells | Metacells | Programs | Mean panel coverage | Mean usable marker fraction |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for dataset, group in coverage_df.groupby("dataset", sort=False):
        lines.append(f"| {dataset} | {int(group.n_cells.iloc[0])} | {int(group.n_metacells.iloc[0])} | {len(group)} | {group.panel_coverage_fraction.mean():.3f} | {group.usable_marker_fraction.mean():.3f} |")
    lines += [
        "",
        "## Interpretation rules",
        "",
        "- `gene_present=false` means the gene is absent from the measured raw panel; it is skipped rather than scored as a negative marker.",
        "- `usable_for_annotation` requires actual detection in raw cells and metacells; sparse but present markers remain auditable.",
        "- Targeted-panel gaps lower confidence and trigger broad `*-like`, mixed, or unresolved labels when evidence is insufficient.",
        "- Functional states use lineage-aware calibration pools; epithelial/stromal, myeloid, T/NK, B/plasma, and broad pools are not globally mixed.",
        "",
        "Machine-readable detail is in `MARKER_AVAILABILITY_BY_DATASET.csv`, `MARKER_PROGRAM_COVERAGE.csv`, and `MARKER_PANEL_GAPS.csv`.",
    ]
    (out / "MARKER_AUDIT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
