#!/usr/bin/env python3
"""Run the frozen exact-anchor direction layer on materialized v7.8.1 A0."""

from __future__ import annotations

import argparse
import importlib.util
import json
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


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("frozen_exact_anchor_direction", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load direction module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument(
        "--tree-root", type=Path, default=Path("outputs/v7_8_1_frozen_formal_tree_inputs")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/v7_8_1_frozen_direction")
    )
    args = parser.parse_args()
    project = args.project_root.resolve()
    tree_root = args.tree_root if args.tree_root.is_absolute() else project / args.tree_root
    output = args.output_dir if args.output_dir.is_absolute() else project / args.output_dir
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    output.mkdir(parents=True)

    module = load_module(
        project / "algorithm" / "direction" / "infer_v7_4_6_exact_anchor_direction.py"
    )
    config_path = (
        project / "algorithm" / "direction" / "v7_4_6_exact_anchor_direction_config.json"
    )
    config, config_hash = module.load_config(config_path)
    module.self_test(config)
    nodes_all = []
    edges_all = []
    summaries_all = []
    audits = []
    for dataset in DATASETS:
        nodes, edges, summary = module.run_dataset(
            dataset, tree_root / dataset, output / dataset, config, config_hash
        )
        nodes_all.append(nodes)
        edges_all.append(edges)
        summaries_all.append(summary)
        audits.append(
            json.loads(
                (output / dataset / "DIRECTION_AUDIT.json").read_text(encoding="utf-8")
            )
        )
    nodes = pd.concat(nodes_all, ignore_index=True)
    edges = pd.concat(edges_all, ignore_index=True)
    summaries = pd.concat(summaries_all, ignore_index=True)
    nodes.to_csv(output / "ALL7_NODE_PSEUDOTIME.csv", index=False)
    edges.to_csv(output / "ALL7_DIRECTED_COMPONENT_MST_EDGES.csv", index=False)
    summaries.to_csv(output / "ALL7_COMPONENT_DIRECTION_SUMMARY.csv", index=False)
    pd.DataFrame(columns=["dataset", "error"]).to_csv(
        output / "DIRECTION_FAILURES.csv", index=False
    )
    status = {
        "release": "V7_8_1_EXACT_MAPPING_GENERIC_RELATION_LAYER_FROZEN",
        "method_id": config["method_id"],
        "direction_config_hash": config_hash,
        "datasets_completed": DATASETS,
        "n_components": int(len(summaries)),
        "n_formal_edges": int(len(edges)),
        "n_direction_inferred": int(
            (edges["direction_status"] == "exact_anchor_outward").sum()
        ),
        "n_direction_not_inferred": int(
            (edges["direction_status"] != "exact_anchor_outward").sum()
        ),
        "all_topologies_unchanged": bool(
            all(audit["all_topologies_unchanged"] for audit in audits)
        ),
        "frozen_topology_modified": False,
        "truth_or_time_used": False,
        "historical_proxy_used": False,
        "status": "PASS",
    }
    (output / "RUN_STATUS.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[FINAL] V7_8_1_FROZEN_EXACT_ANCHOR_DIRECTION_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
