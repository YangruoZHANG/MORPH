#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run the stage-by-stage Truth-First visualization atlas for all datasets."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]


def dataset_config(project_root: Path, dataset: str) -> dict[str, Path | None]:
    if dataset == "xenium_breast":
        run_dir = project_root / "outputs" / "tme_v7_4_3_2" / dataset
        annotation = project_root / "outputs" / "truth_first_annotation_v2_3_1_full" / dataset / f"{dataset}_node_annotations_v2_3_1.csv"
    elif dataset == "xenium_pancreatic":
        run_dir = project_root / "outputs" / "tme_v7_4_3_2_pancreatic_rerun" / dataset
        annotation = project_root / "outputs" / "truth_first_annotation_v3_2_pancreatic_structure_only" / dataset / f"{dataset}_node_annotations_v3_2.csv"
    else:
        run_dir = project_root / "outputs" / "tme_v7_4_3_2_full_run" / dataset
        candidate = project_root / "outputs" / "truth_first_annotation_v3_2_multicompartment" / dataset / f"{dataset}_node_annotations_v3_2.csv"
        annotation = candidate if candidate.is_file() else None
    raw = project_root / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cells.h5ad"
    return {"run_dir": run_dir, "raw": raw, "annotation": annotation}


def build_master(output_root: Path, rows: list[dict]) -> None:
    run_table = pd.DataFrame(rows)
    run_table.to_csv(output_root / "ALL_DATASETS_RUN_STATUS.csv", index=False, encoding="utf-8-sig")
    manifests = []
    stage_tables = []
    for row in rows:
        if row["status"] != "PASS":
            continue
        dataset = row["dataset"]
        ds_root = Path(row["output_dir"])
        manifest_path = ds_root / "VISUALIZATION_MANIFEST.csv"
        stage_path = ds_root / "VISUALIZATION_STAGE_SUMMARY.csv"
        if manifest_path.is_file():
            table = pd.read_csv(manifest_path)
            table.insert(0, "dataset", dataset)
            manifests.append(table)
        if stage_path.is_file():
            table = pd.read_csv(stage_path)
            table.insert(0, "dataset", dataset)
            stage_tables.append(table)
    master_manifest = pd.concat(manifests, ignore_index=True) if manifests else pd.DataFrame()
    master_stages = pd.concat(stage_tables, ignore_index=True) if stage_tables else pd.DataFrame()
    master_manifest.to_csv(output_root / "ALL_DATASETS_VISUALIZATION_MANIFEST.csv", index=False, encoding="utf-8-sig")
    master_stages.to_csv(output_root / "ALL_DATASETS_STAGE_SUMMARY.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# All-dataset Truth-First full-sequence visualization report",
        "",
        "每个数据集均按 candidate roots/anchors → candidate trees → soft assignment → tree-tree relations → CMI-E → refinement → Truth-First gate → biological endpoint context 的统一顺序输出。",
        "",
        "UMAP 对每个数据集独立重算；二维展示组合仅依据 neighbourhood preservation 与 candidate-tree geometry 选择，不使用 biological labels。",
        "",
        "## Run status",
        "",
        "| dataset | status | figures | PNG | PDF | annotation | final backbone edges |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['status']} | {row.get('figures', 0)} | {row.get('png', 0)} | {row.get('pdf', 0)} | {row.get('annotation', 'none')} | {row.get('final_backbone_edges', 0)} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation guardrails",
            "",
            "- GSE 与 GSE193460 没有冻结的 biological annotation，只生成结构和失败诊断，不补造标签。",
            "- final backbone 为0的数据集只允许 structure-only interpretation。",
            "- candidate arrow、soft assignment、tree contact、CMI-E 与 UMAP axis 均不自动构成 biological time、fate、interaction 或 causal transition。",
            "- 已有标签的数据集仍按各自 annotation reliability/visualization readiness 限制解释。",
        ]
    )
    (output_root / "ALL_DATASETS_FULL_VISUALIZATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--reuse-umap", action="store_true")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    logs = output_root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    engine = project_root / "algorithm" / "可视化" / "visualize_pancreatic_truth_first_full_sequence.py"
    rows: list[dict] = []
    for dataset in args.datasets:
        cfg = dataset_config(project_root, dataset)
        ds_out = output_root / dataset
        command = [
            sys.executable,
            str(engine),
            "--dataset",
            dataset,
            "--project-root",
            str(project_root),
            "--run-dir",
            str(cfg["run_dir"]),
            "--raw-h5ad",
            str(cfg["raw"]),
            "--output-root",
            str(ds_out),
            "--dpi",
            str(args.dpi),
        ]
        if cfg["annotation"] is not None:
            command.extend(["--annotation-file", str(cfg["annotation"])])
        if args.reuse_umap:
            command.append("--reuse-umap")
        log_path = logs / f"{dataset}.log"
        print(f"[RUN] {dataset}", flush=True)
        with log_path.open("w", encoding="utf-8") as handle:
            process = subprocess.run(command, cwd=project_root, stdout=handle, stderr=subprocess.STDOUT, text=True)
        row = {
            "dataset": dataset,
            "status": "PASS" if process.returncode == 0 else "FAIL",
            "return_code": process.returncode,
            "output_dir": str(ds_out),
            "log": str(log_path),
            "annotation": str(cfg["annotation"]) if cfg["annotation"] is not None else "none",
        }
        if process.returncode == 0:
            manifest = pd.read_csv(ds_out / "VISUALIZATION_MANIFEST.csv")
            row["figures"] = int(len(manifest))
            row["png"] = int(sum(Path(x).is_file() for x in manifest["png"]))
            row["pdf"] = int(sum(Path(x).is_file() for x in manifest["pdf"]))
            backbone = pd.read_csv(Path(cfg["run_dir"]) / "final_selected_backbone_tree_edges.csv")
            row["final_backbone_edges"] = int(len(backbone))
        else:
            row["figures"] = row["png"] = row["pdf"] = row["final_backbone_edges"] = 0
        rows.append(row)
        build_master(output_root, rows)
        print(f"[DONE] {dataset}: {row['status']}", flush=True)
    build_master(output_root, rows)
    failures = [r for r in rows if r["status"] != "PASS"]
    print(f"[COMPLETE] datasets={len(rows)} failures={len(failures)} output={output_root}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
