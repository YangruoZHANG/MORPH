#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run the frozen Truth-First V3.2 annotation rules on the changed v7.4.3.5 trees.

This is an annotation-only stage:
- It never rebuilds metacells, roots, memberships, pseudotime, or tree edges.
- It validates every final tree against the v7.4.3.5 freeze fingerprints.
- It reruns only datasets whose accepted tree changed:
    xenium_lung and xenium_melanoma.
- xenium_breast and GSE245582 are deliberately not rerun.
- GSE193460 remains an abstention and is deliberately not annotated.

Place this file beside:
    algorithm/标签/annotate_truth_first_multicompartment_v3_2.py

Example:
python ".\\algorithm\\标签\\run_truth_first_annotation_v3_2_on_v7_4_3_5.py" `
  --project-root "." `
  --tree-root "outputs\\tme_v7_4_3_5_component_local_origin_all7" `
  --freeze-dir "outputs\\tme_v7_4_3_5_final_freeze" `
  --output-root "outputs\\truth_first_annotation_v3_2_on_tme_v7_4_3_5" `
  --bootstrap-n 50
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from pathlib import Path
from typing import Any

import pandas as pd

import annotate_truth_first_multicompartment_v3_2 as engine


DEFAULT_DATASETS = (
    "xenium_lung",
    "xenium_melanoma",
)

ANNOTATION_RULE_VERSION = (
    "truth_first_annotation_v3.2_multicompartment_final"
    "_on_tme_v7.4.3.5_component_local_origin"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def resolve_path(project: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project / path).resolve()


def load_freeze_decision(freeze_dir: Path) -> dict[str, Any]:
    path = freeze_dir / "FINAL_GO_NO_GO_DECISION.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing final freeze decision: {path}\n"
            "Run finalize_v7_4_3_5_freeze.py before annotation."
        )
    decision = json.loads(path.read_text(encoding="utf-8-sig"))
    if decision.get("tree_method_status") != "FINAL_FROZEN":
        raise RuntimeError(
            f"Tree method is not FINAL_FROZEN: "
            f"{decision.get('tree_method_status')!r}"
        )
    if not bool(decision.get("reproducibility_pass")):
        raise RuntimeError("Freeze decision does not record reproducibility_pass=True.")
    return decision


def load_fingerprint_map(freeze_dir: Path) -> dict[str, str]:
    path = freeze_dir / "FINAL_SCIENTIFIC_FILE_FINGERPRINTS.csv"
    frame = read_csv(path)
    required = {"relative_path", "sha256"}
    if frame.empty or not required.issubset(frame.columns):
        raise ValueError(f"Invalid or missing freeze fingerprint table: {path}")
    return {
        str(row.relative_path).replace("\\", "/"): str(row.sha256).lower()
        for row in frame.itertuples(index=False)
    }


def canonicalize_edges(edges: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    required = {"root_id", "source", "target"}
    missing = required - set(edges.columns)
    if missing:
        raise ValueError(f"Final tree edge table lacks columns: {sorted(missing)}")

    out = edges.copy()
    out["root_id"] = out["root_id"].map(engine.canonical_node_id)

    if "source_name" in out.columns:
        out["source_name"] = out["source_name"].map(engine.canonical_node_id)
    else:
        out["source_name"] = out["source"].map(engine.canonical_node_id)

    if "target_name" in out.columns:
        out["target_name"] = out["target_name"].map(engine.canonical_node_id)
    else:
        out["target_name"] = out["target"].map(engine.canonical_node_id)

    nodes = sorted(
        set(out["source_name"])
        | set(out["target_name"])
        | set(out["root_id"])
    )
    return out, nodes


def make_frozen_tree_reader(
    tree_root: Path,
    fingerprint_map: dict[str, str],
):
    def read_tree(
        project: Path,
        dataset: str,
        tree_path: Path | None = None,
    ) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
        if tree_path is not None:
            raise ValueError(
                "This frozen annotation runner does not accept external tree paths."
            )

        path = tree_root / dataset / "final_selected_backbone_tree_edges.csv"
        if not path.exists():
            raise FileNotFoundError(f"{dataset}: final frozen tree missing: {path}")

        relative_key = (
            f"{dataset}/final_selected_backbone_tree_edges.csv"
        )
        expected = fingerprint_map.get(relative_key)
        if not expected:
            raise ValueError(
                f"{dataset}: no final-tree fingerprint in freeze manifest for "
                f"{relative_key}"
            )

        observed = sha256_file(path).lower()
        if observed != expected:
            raise ValueError(
                f"{dataset}: final-tree fingerprint mismatch\n"
                f"expected={expected}\nobserved={observed}\npath={path}"
            )

        edges = read_csv(path)
        if edges.empty:
            raise ValueError(f"{dataset}: final tree is empty; annotation refused.")

        edges, nodes = canonicalize_edges(edges)
        frozen = {
            "dataset": dataset,
            "final_selected_backbone_tree_edges": str(path),
            "tree_path": path,
            "tree_fingerprint": expected,
            "verified_fingerprint": observed,
            "tree_validation_status": (
                "FINAL_FROZEN_TME_V7_4_3_5_COMPONENT_LOCAL_ORIGIN"
            ),
        }
        return edges, nodes, frozen

    return read_tree


def existing_result_is_valid(
    output_dir: Path,
    dataset: str,
    expected_tree_hash: str,
) -> bool:
    qc_path = output_dir / dataset / f"{dataset}_annotation_qc_v3_2.json"
    if not qc_path.exists():
        return False
    try:
        qc = json.loads(qc_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        qc.get("pipeline_integrity_status") == "PASS"
        and str(qc.get("tree_fingerprint", "")).lower()
        == expected_tree_hash.lower()
        and qc.get("tree_validation_status")
        == "FINAL_FROZEN_TME_V7_4_3_5_COMPONENT_LOCAL_ORIGIN"
    )


def dataset_tree_counts(tree_path: Path) -> tuple[int, int, int]:
    edges = read_csv(tree_path)
    if edges.empty:
        return 0, 0, 0

    roots = (
        edges["root_id"].astype(str).nunique()
        if "root_id" in edges.columns
        else 0
    )
    source_col = "source_name" if "source_name" in edges.columns else "source"
    target_col = "target_name" if "target_name" in edges.columns else "target"
    nodes = len(
        set(edges[source_col].astype(str))
        | set(edges[target_col].astype(str))
    )
    return int(roots), int(nodes), int(len(edges))


def build_master_outputs(
    project: Path,
    tree_root: Path,
    output_root: Path,
    datasets: list[str],
    run_records: list[dict[str, Any]],
) -> None:
    master_rows: list[dict[str, Any]] = []
    readiness_rows: list[dict[str, Any]] = []
    root_frames: list[pd.DataFrame] = []

    records_by_dataset = {
        str(row["dataset"]): row for row in run_records
    }

    for dataset in datasets:
        record = records_by_dataset.get(dataset, {})
        qc_path = (
            output_root
            / dataset
            / f"{dataset}_annotation_qc_v3_2.json"
        )
        if not qc_path.exists():
            master_rows.append(
                {
                    "dataset": dataset,
                    "run_status": record.get("run_status", "FAILED"),
                    "error": record.get("error", "QC output missing"),
                }
            )
            continue

        qc = json.loads(qc_path.read_text(encoding="utf-8"))
        tree_path = (
            tree_root / dataset / "final_selected_backbone_tree_edges.csv"
        )
        roots, tree_nodes, tree_edges = dataset_tree_counts(tree_path)

        row = {
            "dataset": dataset,
            "run_status": record.get("run_status", "PASS"),
            "annotation_rule_version": ANNOTATION_RULE_VERSION,
            "tree_version": "tme_v7_4_3_5_component_local_origin",
            "tree_root_count": roots,
            "tree_node_count": tree_nodes,
            "tree_edge_count": tree_edges,
            **qc,
        }
        master_rows.append(row)

        readiness_rows.append(
            {
                "dataset": dataset,
                "pipeline_integrity_status": qc.get(
                    "pipeline_integrity_status"
                ),
                "annotation_evidence_status": qc.get(
                    "annotation_evidence_status"
                ),
                "visualization_readiness": qc.get(
                    "visualization_readiness"
                ),
                "trajectory_interpretation_readiness": qc.get(
                    "trajectory_interpretation_readiness"
                ),
                "identity_visualizable_count": qc.get(
                    "identity_visualizable_count"
                ),
                "state_visualizable_count": qc.get(
                    "state_visualizable_count"
                ),
                "full_label_visualizable_count": qc.get(
                    "full_label_visualizable_count"
                ),
                "transition_visualizable_count": qc.get(
                    "transition_visualizable_count"
                ),
                "root_annotation_reliable": qc.get(
                    "root_annotation_reliable"
                ),
                "longest_reliable_connected_segment": qc.get(
                    "longest_reliable_connected_segment"
                ),
            }
        )

        root_path = (
            output_root
            / dataset
            / f"{dataset}_root_annotation_audit_v3_2.csv"
        )
        root_frame = read_csv(root_path)
        if not root_frame.empty:
            if "dataset" not in root_frame.columns:
                root_frame.insert(0, "dataset", dataset)
            root_frames.append(root_frame)

    master = pd.DataFrame(master_rows)
    master.to_csv(
        output_root
        / "MASTER_ANNOTATION_QC_V3_2_ON_TME_V7_4_3_5.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (
        output_root
        / "MASTER_ANNOTATION_QC_V3_2_ON_TME_V7_4_3_5.json"
    ).write_text(
        json.dumps(master_rows, ensure_ascii=False, indent=2, default=str)
        + "\n",
        encoding="utf-8",
    )

    pd.DataFrame(readiness_rows).to_csv(
        output_root
        / "FIGURE_READINESS_MANIFEST_V3_2_ON_TME_V7_4_3_5.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if root_frames:
        pd.concat(root_frames, ignore_index=True).to_csv(
            output_root
            / "ROOT_ANNOTATION_AUDIT_V3_2_ON_TME_V7_4_3_5.csv",
            index=False,
            encoding="utf-8-sig",
        )

    report_lines = [
        "# Truth-First V3.2 annotation on frozen tme_v7_4_3_5",
        "",
        "This stage applies the unchanged V3.2 annotation rules to the "
        "two changed, final-frozen v7.4.3.5 trees.",
        "",
        "It does not rebuild or modify any tree artifact.",
        "",
        "| Dataset | Run | Pipeline | Evidence | Visualization | "
        "Trajectory readiness | Identity/state/full | Transitions | "
        "Root reliable |",
        "|---|---|---|---|---|---|---|---:|---|",
    ]

    for row in master_rows:
        if "pipeline_integrity_status" not in row:
            report_lines.append(
                f"| {row['dataset']} | {row.get('run_status')} | "
                f"FAILED | — | — | — | — | — | — |"
            )
            continue
        report_lines.append(
            f"| {row['dataset']} | {row.get('run_status')} | "
            f"{row.get('pipeline_integrity_status')} | "
            f"{row.get('annotation_evidence_status')} | "
            f"{row.get('visualization_readiness')} | "
            f"{row.get('trajectory_interpretation_readiness')} | "
            f"{row.get('identity_visualizable_count')}/"
            f"{row.get('state_visualizable_count')}/"
            f"{row.get('full_label_visualizable_count')} | "
            f"{row.get('transition_visualizable_count')} | "
            f"{row.get('root_annotation_reliable')} |"
        )

    report_lines += [
        "",
        "## Fixed interpretation boundaries",
        "",
        "- Pseudotime remains graph-derived structural progression, not "
        "independent biological time.",
        "- A frozen root is not automatically a biologically validated origin.",
        "- Mixed compositional evidence is not a hybrid single-cell state.",
        "- Only figure-readiness-permitted nodes and transitions may receive "
        "biological wording.",
        "- GSE193460 remains an abstention and is not annotated.",
        "- xenium_breast and GSE245582 are not regenerated in this stage.",
        "",
    ]

    (
        output_root
        / "ANNOTATION_V3_2_ON_TME_V7_4_3_5_REPORT.md"
    ).write_text("\n".join(report_lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument(
        "--tree-root",
        default="outputs/tme_v7_4_3_5_component_local_origin_all7",
    )
    parser.add_argument(
        "--freeze-dir",
        default="outputs/tme_v7_4_3_5_component_local_origin_final_freeze",
    )
    parser.add_argument(
        "--output-root",
        default=(
            "outputs/"
            "truth_first_annotation_v3_2_on_tme_v7_4_3_5"
        ),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
    )
    parser.add_argument(
        "--bootstrap-n",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun a dataset even if a matching PASS result already exists.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project = Path(args.project_root).resolve()
    tree_root = resolve_path(project, args.tree_root)
    freeze_dir = resolve_path(project, args.freeze_dir)
    output_root = resolve_path(project, args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    datasets = [str(x) for x in args.datasets]
    unsupported = sorted(set(datasets) - set(DEFAULT_DATASETS))
    if unsupported:
        raise ValueError(
            f"Unsupported datasets for this changed-tree annotation stage: "
            f"{unsupported}. Allowed: {list(DEFAULT_DATASETS)}"
        )

    decision = load_freeze_decision(freeze_dir)
    fingerprint_map = load_fingerprint_map(freeze_dir)

    accepted_run = Path(str(decision.get("accepted_run", ""))).resolve()
    if accepted_run != tree_root:
        raise ValueError(
            "The requested tree root does not match the accepted run recorded "
            "by the freeze decision.\n"
            f"freeze accepted_run={accepted_run}\n"
            f"requested tree_root={tree_root}"
        )

    engine.DATASETS = tuple(datasets)
    engine.VERSION = ANNOTATION_RULE_VERSION
    engine.read_tree = make_frozen_tree_reader(
        tree_root=tree_root,
        fingerprint_map=fingerprint_map,
    )

    run_records: list[dict[str, Any]] = []
    failures = 0

    for dataset in datasets:
        tree_key = (
            f"{dataset}/final_selected_backbone_tree_edges.csv"
        )
        expected_hash = fingerprint_map.get(tree_key)
        if not expected_hash:
            raise ValueError(
                f"No frozen final-tree fingerprint for {dataset}"
            )

        if (
            not args.force
            and existing_result_is_valid(
                output_root,
                dataset,
                expected_hash,
            )
        ):
            print(f"[SKIP] {dataset}: matching PASS annotation exists.")
            run_records.append(
                {
                    "dataset": dataset,
                    "run_status": "SKIPPED_VALID",
                    "tree_fingerprint": expected_hash,
                }
            )
            continue

        print(f"[START] {dataset}", flush=True)
        try:
            qc = engine.annotate(
                project=project,
                dataset=dataset,
                output_root=output_root,
                n_bootstrap=int(args.bootstrap_n),
                run_dir=tree_root / dataset,
                structure_only=False,
                skip_v31_comparison=True,
            )

            if qc.get("pipeline_integrity_status") != "PASS":
                raise RuntimeError(
                    f"{dataset}: pipeline_integrity_status="
                    f"{qc.get('pipeline_integrity_status')}"
                )

            if str(qc.get("tree_fingerprint", "")).lower() != expected_hash:
                raise RuntimeError(
                    f"{dataset}: annotation QC tree fingerprint mismatch"
                )

            print(
                f"[PASS] {dataset} "
                f"nodes={qc.get('n_nodes')} "
                f"edges={qc.get('n_edges')} "
                f"identity/state/full="
                f"{qc.get('identity_visualizable_count')}/"
                f"{qc.get('state_visualizable_count')}/"
                f"{qc.get('full_label_visualizable_count')} "
                f"transitions={qc.get('transition_visualizable_count')}",
                flush=True,
            )
            run_records.append(
                {
                    "dataset": dataset,
                    "run_status": "PASS",
                    "tree_fingerprint": expected_hash,
                    "qc": qc,
                }
            )
        except Exception as exc:
            failures += 1
            print(f"[FAILED] {dataset}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            run_records.append(
                {
                    "dataset": dataset,
                    "run_status": "FAILED",
                    "tree_fingerprint": expected_hash,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    build_master_outputs(
        project=project,
        tree_root=tree_root,
        output_root=output_root,
        datasets=datasets,
        run_records=run_records,
    )

    (
        output_root / "ANNOTATION_RUN_RECORDS.json"
    ).write_text(
        json.dumps(run_records, ensure_ascii=False, indent=2, default=str)
        + "\n",
        encoding="utf-8",
    )

    print(f"[REPORT] {output_root}")
    if failures:
        print(f"[FINAL] FAILED_DATASETS={failures}")
        return 1

    print("[FINAL] ANNOTATION_STAGE_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


