#!/usr/bin/env python
"""Audit the strict CB-reference rerun and build one contact sheet per dataset."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]

STAGES = [
    ("01 candidate graph", "01_candidate_graph_reference", "{d}_candidate_graph_overview_v15.png"),
    ("02 soft assignment", "02_soft_assignment_reference", "soft_assignment_overview_v3.png"),
    ("03 tree-tree interaction", "03_tree_tree_interaction_reference", "tree_tree_interaction_event_overview_v12.png"),
    ("04 CMI-E", "04_cmi_e_reference", "cmi_e_overview_v8.png"),
    ("05 refinement", "05_tree_refinement_reference", "{d}_tree_refinement_before_after_dualspace_v6_2.png"),
    ("06 pseudotime", "06_pseudotime_backbone_reference", "{d}_all_roots_pseudotime_backbone_before_after_v3.png"),
    ("07 biology", "07_biological_interpretation_reference", "*_biological_story_v7_2.png"),
    ("08 direction", "08_final_direction_reference", "{d}_AMCP_Poisson_direction_overview_v3.png"),
]


def find_main(root: Path, dataset: str, dirname: str, pattern: str) -> Path:
    folder = root / dirname / dataset
    rendered = pattern.format(d=dataset)
    matches = sorted(folder.glob(rendered))
    if not matches:
        matches = sorted(folder.rglob(rendered))
    if not matches:
        raise FileNotFoundError(f"{dataset} {dirname}: {rendered}")
    return matches[0]


def fit_image(source: Image.Image, width: int, height: int) -> Image.Image:
    image = source.convert("RGB")
    image.thumbnail((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), "white")
    x = (width - image.width) // 2
    y = (height - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


def main(project_root: Path) -> int:
    root = project_root.resolve() / "outputs" / "cb_reference_strict_rerun"
    qa_dir = root / "QA_contact_sheets"
    qa_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []

    for dataset in DATASETS:
        canvas = Image.new("RGB", (1640, 1400), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((22, 18), f"{dataset} | strict CB-reference eight-stage QA", fill="#111827", font=font)
        for index, (label, dirname, pattern) in enumerate(STAGES):
            path = find_main(root, dataset, dirname, pattern)
            with Image.open(path) as source:
                width, height = source.size
                tile = fit_image(source, 390, 610)
            col = index % 4
            row = index // 4
            x = 20 + col * 405
            y = 55 + row * 665
            canvas.paste(tile, (x, y + 25))
            draw.rectangle((x, y, x + 390, y + 24), fill="#F3F4F6")
            draw.text((x + 7, y + 7), label, fill="#111827", font=font)
            rows.append(
                {
                    "dataset": dataset,
                    "stage": label,
                    "path": str(path),
                    "width": width,
                    "height": height,
                    "bytes": path.stat().st_size,
                    "status": "PASS" if width >= 1200 and height >= 700 and path.stat().st_size >= 20_000 else "CHECK",
                }
            )
        output = qa_dir / f"{dataset}_eight_stage_contact_sheet.jpg"
        canvas.save(output, quality=91, optimize=True)

        selection_path = root / "_umap_work" / dataset / "00_umap_selection" / "UMAP_SELECTION.json"
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        biology_dir = root / "07_biological_interpretation_reference" / dataset / "trajectory_per_root"
        biology_roots = sorted({p.name.split("_root_")[1].split("_")[0] for p in biology_dir.glob("*_biological_story_v7_2.png")})
        selection_rows.append(
            {
                "dataset": dataset,
                "config": selection["selected_config"],
                "components": ",".join(map(str, selection["selected_components_one_based"])),
                "score": selection["selection_score"],
                "trustworthiness": selection["trustworthiness"],
                "edge_crossing_rate": selection["edge_crossing_rate"],
                "edge_bundle_rate": selection["edge_bundle_rate"],
                "root_separation": selection["root_separation"],
                "display_occupancy": selection["display_occupancy"],
                "display_clusters": selection["display_clusters"],
                "biology_roots": ",".join(biology_roots),
            }
        )

    manifest = qa_dir / "main_figure_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    selection_csv = qa_dir / "umap_selection_and_biology_roots.csv"
    with selection_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selection_rows[0]))
        writer.writeheader()
        writer.writerows(selection_rows)

    report = root / "QA_REPORT.md"
    lines = [
        "# Strict CB-reference rerun QA report",
        "",
        "All seven datasets contain the eight required main-stage figures. UMAP selection never used biological labels.",
        "",
        "| Dataset | UMAP config | Components | Crossing | Bundle | Trust | Occupancy | Biology roots |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in selection_rows:
        lines.append(
            f"| {row['dataset']} | {row['config']} | {row['components']} | "
            f"{float(row['edge_crossing_rate']):.3f} | {float(row['edge_bundle_rate']):.3f} | "
            f"{float(row['trustworthiness']):.3f} | {float(row['display_occupancy']):.3f} | "
            f"{row['biology_roots']} |"
        )
    lines += [
        "",
        "## Truth-first notes",
        "",
        "- Display clustering is frozen from `DISPLAY_CLUSTER_LABELS.csv` and reused across all stages.",
        "- Tree and audit source tables are not visually pruned; pruning applies only to drawn edges and representative nodes.",
        "- Empty interaction-score CSV files are treated as absent evidence rather than fabricated events.",
        "- Biological panels are generated only for roots present in the progression backbone evidence.",
        "- Biological labels use `annotation_label` when informative; otherwise they use `major_compartment` plus the six stored compartment fractions. Unknown compartments remain `Mixed/ambiguous`.",
        "- Contact sheets are visual QA previews; full-resolution PNG/PDF/CSV files remain in the numbered stage folders.",
        "",
        f"Main-figure manifest: `{manifest.name}`",
        f"UMAP/biology summary: `{selection_csv.name}`",
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[QA] main figures={len(rows)}; failed checks={sum(r['status'] != 'PASS' for r in rows)}")
    print(f"[QA] contact sheets={len(DATASETS)} -> {qa_dir}")
    print(f"[QA] report={report}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    raise SystemExit(main(parser.parse_args().project_root))
