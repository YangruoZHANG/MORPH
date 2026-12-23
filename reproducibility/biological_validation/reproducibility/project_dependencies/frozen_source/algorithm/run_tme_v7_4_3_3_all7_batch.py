#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run v7.4.3.3 anchor-bridge side-by-side on all seven datasets.

This runner writes only to a new v7.4.3.3 output root. It does not modify any
frozen v7.4.3.2 tree or V3.2 annotation output. Root tables remain explicit
inputs; this runner does not claim to rerun upstream AMCP root discovery.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd


DATASETS = ("GSE", "GSE193460", "GSE245582", "xenium_breast", "xenium_lung", "xenium_melanoma", "xenium_pancreatic")
ROOT_TABLES = {
    "GSE": "selected_roots_GSE.csv",
    "GSE193460": "selected_roots_GSE193460.csv",
    "GSE245582": "selected_roots_GSE245582.csv",
    "xenium_breast": "selected_roots_breast.csv",
    "xenium_lung": "selected_roots_lung.csv",
    "xenium_melanoma": "selected_roots_melanoma.csv",
    "xenium_pancreatic": "selected_roots_pancreatic.csv",
}
PIPELINE_REL = Path(
    "algorithm/CASCAT-MR-CMI-E-Gate_v7.4.3.3_anchor_bridge"
    "/run_tme_soft_multiroot_tree_pipeline_progression_refined.py"
)
REQUIRED_FINAL = "final_selected_backbone_tree_edges.csv"


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def resolve_unique(root: Path, filename: str) -> Path:
    matches = sorted(root.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one {filename} under {root}; found {matches}")
    return matches[0]


def node_set(df: pd.DataFrame) -> set[int]:
    if df.empty or not {"source", "target"}.issubset(df.columns):
        return set()
    return set(df["source"].dropna().astype(int)) | set(df["target"].dropna().astype(int))


def structural_qc(dataset: str, outdir: Path, process_return_code: int, command: list[str], log_path: Path, start: str, finish: str) -> dict[str, Any]:
    final_path = outdir / REQUIRED_FINAL
    edges = read_csv(final_path)
    required = {"root_id", "root_pos", "source", "target"}
    schema_ok = required.issubset(edges.columns)
    unique_edges = edges[["root_pos", "source", "target"]].drop_duplicates() if schema_ok else pd.DataFrame()
    endpoints = pd.DataFrame()
    shared_nodes: list[int] = []
    components = 0
    if schema_ok:
        rows = []
        for row in edges[["root_pos", "source", "target"]].itertuples(index=False):
            rows.extend([(int(row.root_pos), int(row.source)), (int(row.root_pos), int(row.target))])
        endpoints = pd.DataFrame(rows, columns=["root_pos", "node"]).drop_duplicates()
        shared_nodes = sorted(int(node) for node, count in endpoints.groupby("node")["root_pos"].nunique().items() if int(count) > 1)
        graph = nx.Graph()
        graph.add_edges_from(edges[["source", "target"]].itertuples(index=False, name=None))
        components = nx.number_connected_components(graph)

    gate = read_csv(outdir / "trajectory_truth_gate_by_root.csv")
    overview = read_csv(outdir / "truth_first_validation_overview.csv")
    decisions = read_csv(outdir / "tree_selection_decisions.csv")
    convergence = read_csv(outdir / "convergence_nodes.csv")
    connectivity = read_csv(outdir / "root_connectivity_audit.csv")

    convergence_text = convergence.astype(str).agg(" ".join, axis=1) if not convergence.empty else pd.Series(dtype=str)
    convergence_candidate_count = int(convergence_text.str.contains("convergence", case=False, na=False).sum())
    collision_candidate_count = int(convergence_text.str.contains("collision", case=False, na=False).sum())
    selected_roots = [str(x) for x in edges.root_id.drop_duplicates().tolist()] if schema_ok and not edges.empty else []
    candidate_roots = [str(x) for x in gate.root_name.drop_duplicates().tolist()] if "root_name" in gate.columns else []
    truth_summary = overview.iloc[0].to_dict() if not overview.empty else {}
    final_edges = int(len(edges))
    valid_structure = bool(
        process_return_code == 0
        and final_path.exists()
        and schema_ok
        and final_edges > 0
        and len(node_set(edges)) > 0
        and len(selected_roots) > 0
        and int((edges.source == edges.target).sum()) == 0
        and int(len(edges) - len(unique_edges)) == 0
    )
    if valid_structure:
        status = "PASS"
        failure_reason = ""
    elif process_return_code != 0:
        status = "COMPUTATIONAL_FAILURE"
        failure_reason = f"pipeline return code {process_return_code}; see {log_path}"
    elif final_edges == 0:
        status = "NO_VALID_FINAL_TREE"
        failure_reason = "completed pipeline exported zero Truth-First final backbone edges"
    else:
        status = "STRUCTURAL_QC_FAILURE"
        failure_reason = "final backbone failed structural schema or topology checks"

    return {
        "dataset": dataset,
        "start_time": start,
        "finish_time": finish,
        "return_code": int(process_return_code),
        "status": status,
        "raw_command": json.dumps(command, ensure_ascii=False),
        "log": str(log_path),
        "final_output": str(final_path),
        "final_output_exists": bool(final_path.exists()),
        "source_target_schema_valid": schema_ok,
        "root_count": int(len(selected_roots)),
        "selected_root_identities": "|".join(selected_roots),
        "candidate_root_count": int(len(candidate_roots)),
        "candidate_root_identities": "|".join(candidate_roots),
        "unique_node_count": int(len(node_set(edges))),
        "trajectory_specific_rows": int(len(endpoints)) if schema_ok else 0,
        "edge_count": final_edges,
        "duplicate_edge_count": int(len(edges) - len(unique_edges)) if schema_ok else 0,
        "self_loop_count": int((edges.source == edges.target).sum()) if schema_ok else 0,
        "connected_component_count": int(components),
        "shared_node_count": int(len(shared_nodes)),
        "shared_nodes": "|".join(f"MC{node:04d}" for node in shared_nodes),
        "multi_parent_node_count": int((edges.groupby(["root_pos", "target"]).source.nunique() > 1).sum()) if schema_ok else 0,
        "convergence_candidate_count": convergence_candidate_count,
        "collision_like_candidate_count": collision_candidate_count,
        "selected_candidate_count": int(len(decisions)),
        "truth_first_gate_summary": json.dumps(truth_summary, ensure_ascii=False, default=str),
        "final_selection_status": json.dumps(decisions.to_dict(orient="records"), ensure_ascii=False, default=str),
        "bridge_rescued_root_count": int((pd.to_numeric(connectivity.get("bridge_edge_count", pd.Series(dtype=int)), errors="coerce").fillna(0) > 0).sum()) if not connectivity.empty else 0,
        "bridge_rescued_edge_count": int(pd.to_numeric(connectivity.get("bridge_edge_count", pd.Series(dtype=int)), errors="coerce").fillna(0).sum()) if not connectivity.empty else 0,
        "bridge_rescued_roots": "|".join(connectivity.loc[pd.to_numeric(connectivity.get("bridge_edge_count", pd.Series(dtype=int)), errors="coerce").fillna(0) > 0, "root_name"].astype(str).tolist()) if not connectivity.empty and "root_name" in connectivity.columns else "",
        "failure_reason": failure_reason,
    }


def run_dataset(project: Path, output_root: Path, dataset: str, resume: bool) -> dict[str, Any]:
    data_root = project / "data"
    code_dir = project / PIPELINE_REL.parent
    pipeline = project / PIPELINE_REL
    output_dir = output_root / dataset
    log_dir = output_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{dataset}.log"
    start = now()

    raw_path = project / "data/原始数据" / f"{dataset}.h5ad"
    root_path = project / "data/选择的root" / ROOT_TABLES[dataset]
    if not raw_path.exists():
        raw_path = resolve_unique(data_root, f"{dataset}.h5ad")
    if not root_path.exists():
        root_path = resolve_unique(data_root, ROOT_TABLES[dataset])

    if resume and (output_dir / REQUIRED_FINAL).exists():
        result = structural_qc(dataset, output_dir, 0, [], log_path, start, now())
        if result["status"] == "PASS":
            result["resume_action"] = "skipped_existing_pass"
            return result

    if output_dir.exists() and any(output_dir.iterdir()) and not resume:
        raise FileExistsError(f"Dataset output exists; use --resume to continue safely: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(pipeline),
        "--adata",
        str(raw_path),
        "--dataset-name",
        dataset,
        "--roots-csv",
        str(root_path),
        "--outdir",
        str(output_root),
        "--input-level",
        "auto",
        "--k-neighbors",
        "6",
        "--theta-a",
        "0.30",
        "--theta-secondary",
        "0.25",
        "--markov-sharpen-q",
        "1.5",
        "--shared-ratio-threshold",
        "0.65",
        "--shared-margin-threshold",
        "0.20",
        "--min-shared-evidence-channels",
        "1",
        "--max-active-roots-per-node",
        "2",
    ]
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"START {start}\nCOMMAND {json.dumps(command, ensure_ascii=False)}\n")
        log.flush()
        env = os.environ.copy()
        # Match the existing PowerShell runners and keep the numerical path
        # deterministic/tractable on Windows MKL builds.
        env["OMP_NUM_THREADS"] = "1"
        completed = subprocess.run(
            command,
            cwd=code_dir,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
        log.write(f"RETURN_CODE {completed.returncode}\n")
    finish = now()
    result = structural_qc(dataset, output_dir, completed.returncode, command, log_path, start, finish)
    result["raw_input"] = str(raw_path)
    result["root_table"] = str(root_path)
    result["resume_action"] = "ran_current_final_entrypoint"
    return result


def write_reports(output_root: Path, results: list[dict[str, Any]]) -> None:
    frame = pd.DataFrame(results).sort_values("dataset").reset_index(drop=True)
    frame.to_csv(output_root / "MASTER_TREE_QC.csv", index=False, encoding="utf-8-sig")
    (output_root / "MASTER_TREE_QC.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    lines = [
        "# v7.4.3.3 anchor-bridge all-seven tree run report",
        "",
        "This report covers a new side-by-side rerun of all seven datasets. Existing v7.4.3.2 trees and V3.2 annotations are not modified.",
        "",
        "## Results",
        "",
        "| Dataset | Status | Roots | Nodes | Edges | Bridge roots | Bridge edges | Shared | Convergence | Collision-like | Return code |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            f"| {row['dataset']} | {row['status']} | {row['root_count']} | {row['unique_node_count']} | {row['edge_count']} | {row.get('bridge_rescued_root_count', 0)} | {row.get('bridge_rescued_edge_count', 0)} | {row['shared_node_count']} | {row['convergence_candidate_count']} | {row['collision_like_candidate_count']} | {row['return_code']} |"
        )
    lines += [
        "",
        "## Execution policy",
        "",
        "- Entrypoint: `algorithm/CASCAT-MR-CMI-E-Gate_v7.4.3.3_anchor_bridge/run_tme_soft_multiroot_tree_pipeline_progression_refined.py`.",
        "- Inputs are the seven real files under `data/原始数据/*.h5ad` and their explicit root tables under `data/选择的root`.",
        "- Root count is read from each dataset's explicit selected-root table; no fixed final root count is imposed. This is not an end-to-end AMCP root-discovery rerun.",
        "- Failure states are preserved as `NO_VALID_FINAL_TREE`, `COMPUTATIONAL_FAILURE`, or `STRUCTURAL_QC_FAILURE`; no synthetic or static fallback is created.",
        "- No biological annotation scripts were invoked.",
        "",
        "Machine-readable detail is in `MASTER_TREE_QC.csv` and `MASTER_TREE_QC.json`.",
    ]
    (output_root / "FULL_TREE_RUN_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output-root", default="outputs/tme_v7_4_3_3_anchor_bridge_all7")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report-only", action="store_true", help="Recompute QC/report fields from existing dataset outputs without rerunning the tree pipeline")
    args = parser.parse_args()

    project = Path(args.project_root).resolve()
    output_root = (project / args.output_root).resolve()
    protected = [
        (project / "outputs/tme_v7_4_3_2").resolve(),
        (project / "outputs/tme_v7_4_3_2_full_run").resolve(),
        (project / "outputs/truth_first_annotation_v3_2_multicompartment").resolve(),
    ]
    for frozen in protected:
        if output_root == frozen or frozen in output_root.parents:
            raise ValueError(f"Refusing to write v7.4.3.3 results inside protected output: {frozen}")
    pipeline = project / PIPELINE_REL
    if not pipeline.exists():
        raise FileNotFoundError(pipeline)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "logs").mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for dataset in DATASETS:
        print(f"[START] {dataset}", flush=True)
        try:
            if args.report_only:
                dataset_dir = output_root / dataset
                result = structural_qc(dataset, dataset_dir, 0, [], output_root / "logs" / f"{dataset}.log", now(), now())
                result["report_only"] = True
            else:
                result = run_dataset(project, output_root, dataset, args.resume)
        except Exception as exc:
            result = {
                "dataset": dataset,
                "start_time": now(),
                "finish_time": now(),
                "return_code": 2,
                "status": "INPUT_OR_ORCHESTRATION_FAILURE",
                "failure_reason": str(exc),
            }
        results.append(result)
        print(
            f"[{result['status']}] {dataset} roots={result.get('root_count', 0)} edges={result.get('edge_count', 0)}",
            flush=True,
        )

    write_reports(output_root, results)
    print(f"[REPORT] {output_root}", flush=True)
    return 0 if all(row.get("status") in {"PASS", "NO_VALID_FINAL_TREE"} for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
