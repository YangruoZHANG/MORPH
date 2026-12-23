#!/usr/bin/env python3
"""Create a legacy-compatible, non-destructive adapter for frozen v7.8.1 A0."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_run_tables(
    dataset: str, run_dir: Path, formal_dir: Path, direction_dir: Path
) -> dict:
    resolved = pd.read_csv(run_dir / "resolved_roots.csv")
    root_meta = resolved.set_index(resolved["root_id"].astype(str))
    names = pd.read_csv(formal_dir / "U_BY_NODE.csv")[["node_id", "node_name"]]
    names["node_id"] = names["node_id"].astype(int)
    name_map = dict(zip(names["node_id"], names["node_name"].astype(str)))
    direction_nodes = pd.read_csv(direction_dir / "NODE_PSEUDOTIME_BY_ROOT_COMPONENT.csv")
    direction_edges = pd.read_csv(direction_dir / "DIRECTED_COMPONENT_MST_EDGES.csv")

    def legacy_root_index(meta: pd.Series) -> int:
        for column in ["root_index", "resolved_index", "subset_index"]:
            if column in meta.index and pd.notna(meta[column]):
                return int(float(meta[column]))
        raise RuntimeError(f"{dataset}/{meta.name}: no legacy root index")

    edge_rows = []
    for row in direction_edges.itertuples(index=False):
        root = str(row.root_cluster)
        inferred = str(row.direction_status) == "exact_anchor_outward"
        node_u, node_v = int(row.node_u), int(row.node_v)
        if inferred:
            source = int(float(row.oriented_source))
            target = int(float(row.oriented_target))
            direction = "source_to_target"
        else:
            source, target = node_u, node_v
            direction = "not_inferred"
        pt_u = getattr(row, "node_u_pseudotime", np.nan)
        pt_v = getattr(row, "node_v_pseudotime", np.nan)
        pt_map = {node_u: pt_u, node_v: pt_v}
        cost = float(row.edge_cost)
        meta = root_meta.loc[root]
        edge_rows.append(
            {
                "root_id": root,
                "root_pos": int(meta.root_pos),
                "root_index": legacy_root_index(meta),
                "source": source,
                "target": target,
                "source_name": name_map[source],
                "target_name": name_map[target],
                "component_id": int(row.component_id),
                "component_hash": str(row.component_hash),
                "cost_base": cost,
                "base_cost": cost,
                "cost_final": cost,
                "edge_cost": cost,
                "S_global": 1.0 / max(cost, 1e-12),
                "pseudotime_source": pt_map.get(source, np.nan),
                "pseudotime_target": pt_map.get(target, np.nan),
                "oriented_source": source if inferred else np.nan,
                "oriented_target": target if inferred else np.nan,
                "direction": direction,
                "direction_status": str(row.direction_status),
                "tree_label": "frozen_A0_component_mst",
                "selected_from_tree_label": "v7.8.1_exact_mapping_relation_layer_FROZEN",
                "tree_form": "component_mst_forest",
            }
        )
    edges = pd.DataFrame(edge_rows)
    for name in [
        "final_selected_tree_edges.csv",
        "root_specific_tree_edges.csv",
        "final_selected_backbone_tree_edges.csv",
    ]:
        edges.to_csv(run_dir / name, index=False)

    node_rows = []
    for row in direction_nodes.itertuples(index=False):
        root = str(row.root_cluster)
        meta = root_meta.loc[root]
        tree_distance = getattr(row, "tree_distance_from_exact_anchor", np.nan)
        normalized_distance = getattr(row, "normalized_tree_distance", np.nan)
        membership_distance = getattr(row, "membership_distance", np.nan)
        initial_hybrid = getattr(row, "initial_hybrid_pseudotime", np.nan)
        selected = getattr(row, "constrained_pseudotime", np.nan)
        node_rows.append(
            {
                "root_pos": int(meta.root_pos),
                "node_id": int(row.node_id),
                "tree_label": "frozen_A0_component_mst",
                "tree_distance_pseudotime": tree_distance,
                "normalized_tree_distance": normalized_distance,
                "membership_pseudotime": membership_distance,
                "progression_score_pseudotime": normalized_distance,
                "hybrid_pseudotime": initial_hybrid,
                "selected_pseudotime": selected,
                "selected_pseudotime_method": "exact_anchor_constrained",
                "selected_from_tree_label": "v7.8.1_exact_mapping_relation_layer_FROZEN",
                "component_id": int(row.component_id),
                "direction_status": str(row.direction_status),
            }
        )
    pseudotime = pd.DataFrame(node_rows)
    pseudotime.to_csv(run_dir / "final_selected_pseudotime.csv", index=False)
    pseudotime.drop(columns=["component_id", "direction_status"]).to_csv(
        run_dir / "pseudotime_table.csv", index=False
    )

    summaries = []
    for root, subset in edges.groupby("root_id", sort=False):
        meta = root_meta.loc[str(root)]
        nodes_for_root = set(subset["source"].astype(int)) | set(
            subset["target"].astype(int)
        )
        summaries.append(
            {
                "root_pos": int(meta.root_pos),
                "root_index": legacy_root_index(meta),
                "tree_edges": int(len(subset)),
                "n_components": int(subset["component_id"].nunique()),
                "tree_nodes": int(len(nodes_for_root)),
                "tree_label": "frozen_A0_component_mst",
                "tree_form": "component_mst_forest",
            }
        )
    pd.DataFrame(summaries).to_csv(
        run_dir / "final_selected_tree_summaries.csv", index=False
    )
    return {
        "dataset": dataset,
        "n_edges": int(len(edges)),
        "n_roots": int(edges["root_id"].nunique()),
        "n_components": int(
            edges[["root_id", "component_id"]].drop_duplicates().shape[0]
        ),
        "n_direction_inferred": int(
            (edges["direction_status"] == "exact_anchor_outward").sum()
        ),
        "topology_source": str(formal_dir / "COMPONENT_MST_EDGES.csv"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument(
        "--source-adapter",
        type=Path,
        default=Path("outputs/v7_4_7_legacy_visualization_adapter"),
    )
    parser.add_argument(
        "--formal-root", type=Path, default=Path("outputs/v7_8_1_frozen_formal_tree_inputs")
    )
    parser.add_argument(
        "--direction-root", type=Path, default=Path("outputs/v7_8_1_frozen_direction")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/v7_8_1_frozen_visualization_adapter")
    )
    args = parser.parse_args()
    project = args.project_root.resolve()
    source = args.source_adapter if args.source_adapter.is_absolute() else project / args.source_adapter
    formal = args.formal_root if args.formal_root.is_absolute() else project / args.formal_root
    direction = (
        args.direction_root if args.direction_root.is_absolute() else project / args.direction_root
    )
    output = args.output_dir if args.output_dir.is_absolute() else project / args.output_dir
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    shutil.copytree(source, output)

    audits = []
    for dataset in DATASETS:
        run_dir = output / "trees_v6_cmi_e" / f"{dataset}_metacell"
        audit = write_run_tables(
            dataset, run_dir, formal / dataset, direction / dataset
        )
        audits.append(audit)
        print(
            f"[PASS] {dataset}: roots={audit['n_roots']} "
            f"components={audit['n_components']} edges={audit['n_edges']}",
            flush=True,
        )
    status = {
        "release": "V7_8_1_EXACT_MAPPING_GENERIC_RELATION_LAYER_FROZEN",
        "legacy_source_adapter": str(source),
        "legacy_source_adapter_unchanged": True,
        "frozen_A0_sha256": sha256(
            project
            / "outputs"
            / "v7_8_1_exact_mapping_generic_relation_layer_FROZEN"
            / "A0_TRAJECTORY_EDGES_READONLY.csv"
        ),
        "datasets": audits,
        "status": "PASS",
    }
    (output / "V7_8_1_ADAPTER_STATUS.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[FINAL] V7_8_1_FROZEN_LEGACY_ADAPTER_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
