#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create read-only references and byte fingerprints for the three PASS trees."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd


DATASETS = ("GSE245582", "xenium_lung", "xenium_melanoma")
ELIGIBILITY = {
    "GSE245582": "FROZEN_FOR_EXPLORATORY_ANNOTATION",
    "xenium_lung": "FROZEN_FOR_ANNOTATION_WITH_WARNINGS",
    "xenium_melanoma": "FROZEN_FOR_ANNOTATION_WITH_WARNINGS",
}


def sha256(path: Path) -> str:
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


def tree_qc(edges: pd.DataFrame) -> dict[str, Any]:
    required = {"root_id", "root_pos", "source", "target"}
    if not required.issubset(edges.columns):
        return {"n_nodes": 0, "n_edges": int(len(edges)), "n_components": 0, "n_self_loops": 0, "n_duplicate_edges": 0, "n_multi_parent_nodes": 0, "root": "", "structure_qc_status": "INVALID_SCHEMA"}
    endpoints = pd.concat([
        edges[["root_pos", "source"]].rename(columns={"source": "node"}),
        edges[["root_pos", "target"]].rename(columns={"target": "node"}),
    ], ignore_index=True).drop_duplicates()
    unique_edges = edges[["root_pos", "source", "target"]].drop_duplicates()
    graph = nx.Graph()
    graph.add_edges_from(edges[["source", "target"]].itertuples(index=False, name=None))
    return {
        "n_nodes": int(len(endpoints)),
        "n_edges": int(len(edges)),
        "n_components": int(nx.number_connected_components(graph)) if graph.number_of_nodes() else 0,
        "n_self_loops": int((edges.source == edges.target).sum()),
        "n_duplicate_edges": int(len(edges) - len(unique_edges)),
        "n_multi_parent_nodes": int((edges.groupby(["root_pos", "target"]).source.nunique() > 1).sum()),
        "root": "|".join(str(x) for x in edges.root_id.drop_duplicates()),
        "structure_qc_status": "PASS" if len(edges) > 0 else "NO_VALID_FINAL_TREE",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--run-root", default="outputs/tme_v7_4_3_2_full_run")
    parser.add_argument("--qc-root", default="outputs/tme_v7_4_3_2_structure_qc")
    parser.add_argument("--output-root", default="outputs/tme_v7_4_3_2_frozen_trees")
    args = parser.parse_args()
    project = Path(args.project_root).resolve()
    run_root = (project / args.run_root).resolve()
    qc_root = (project / args.qc_root).resolve()
    out = (project / args.output_root).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ref_root = out / "references"
    ref_root.mkdir(parents=True, exist_ok=True)
    frozen_at = datetime.now().astimezone().isoformat(timespec="seconds")
    summary = read_csv(qc_root / "STRUCTURE_QC_SUMMARY.csv")
    manifest: list[dict[str, Any]] = []
    for dataset in DATASETS:
        source_dir = run_root / dataset
        tree = source_dir / "final_selected_backbone_tree_edges.csv"
        if not tree.exists():
            raise FileNotFoundError(tree)
        edges = read_csv(tree)
        qc = tree_qc(edges)
        qrow = summary[summary.dataset.astype(str) == dataset].iloc[0].to_dict() if not summary.empty and (summary.dataset.astype(str) == dataset).any() else {}
        warning = str(qrow.get("warnings", ""))
        record = {
            "dataset": dataset,
            "root": qc["root"],
            "source_tree_directory": str(source_dir),
            "final_selected_backbone_tree_edges": str(tree),
            "n_nodes": qc["n_nodes"],
            "n_edges": qc["n_edges"],
            "n_components": qc["n_components"],
            "n_self_loops": qc["n_self_loops"],
            "n_duplicate_edges": qc["n_duplicate_edges"],
            "n_multi_parent_nodes": qc["n_multi_parent_nodes"],
            "structure_qc_status": qrow.get("status", qc["structure_qc_status"]),
            "annotation_eligibility": ELIGIBILITY[dataset],
            "tree_fingerprint": sha256(tree),
            "fingerprint_rule": "SHA-256 of raw final_selected_backbone_tree_edges.csv bytes, streamed in 1 MiB chunks",
            "frozen_at": frozen_at,
            "warnings": warning,
            "read_only_reference": str(ref_root / f"{dataset}_TREE_REFERENCE.json"),
        }
        ref = {
            "dataset": dataset,
            "reference_type": "read-only-source-reference",
            "source_tree": str(tree),
            "tree_fingerprint": record["tree_fingerprint"],
            "fingerprint_rule": record["fingerprint_rule"],
            "frozen_at": frozen_at,
            "do_not_modify": True,
        }
        (ref_root / f"{dataset}_TREE_REFERENCE.json").write_text(json.dumps(ref, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest.append(record)
    pd.DataFrame(manifest).to_csv(out / "FROZEN_TREE_MANIFEST.csv", index=False, encoding="utf-8-sig")
    (out / "FROZEN_TREE_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    lines = [
        "# Frozen v7.4.3.2 tree references",
        "",
        "This directory contains read-only references, manifests, and byte-wise fingerprints. The original full-run tree CSVs were not moved, copied, overwritten, or regenerated.",
        "",
        "| Dataset | Eligibility | Root | Nodes | Edges | Fingerprint |",
        "|---|---|---|---:|---:|---|",
    ]
    for row in manifest:
        lines.append(f"| {row['dataset']} | {row['annotation_eligibility']} | {row['root']} | {row['n_nodes']} | {row['n_edges']} | `{row['tree_fingerprint']}` |")
    lines += [
        "",
        "## Freeze policy",
        "",
        "- Tree input is the existing `final_selected_backbone_tree_edges.csv` from the confirmed full run.",
        "- No root, edge, topology, threshold, or Truth-First gate was changed.",
        "- `GSE245582` remains an exploratory small-tree annotation input.",
        "- `xenium_breast` is outside this freeze and remains untouched.",
        "- The references are not substitutes for copying the tree: annotation code must read the recorded source path and verify the recorded fingerprint before use.",
    ]
    (out / "FROZEN_TREE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output_root": str(out), "datasets": manifest}, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
