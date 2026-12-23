#!/usr/bin/env python3
"""Build read-only visualization inputs from the frozen v7.8.1 A0 forest.

This script never reconstructs or edits the trajectory method.  It only
materializes connected-component tables required by the already frozen
exact-anchor direction and legacy visualization code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import networkx as nx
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


def canonical_hash(payload: object) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_dataset(
    dataset: str,
    a0: pd.DataFrame,
    source_dir: Path,
    output_dir: Path,
    old_representatives: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    output_dir.mkdir(parents=True, exist_ok=False)
    for name in ["U_BY_NODE.csv", "ROOT_ANCHOR_SETS.csv"]:
        shutil.copy2(source_dir / name, output_dir / name)

    u = pd.read_csv(source_dir / "U_BY_NODE.csv")
    u["node_id"] = u["node_id"].astype(int)
    u["node_name"] = u["node_name"].astype(str)
    id_to_name = dict(zip(u["node_id"], u["node_name"]))
    dataset_edges = a0[a0["dataset"].astype(str) == dataset].copy()
    if dataset_edges.empty:
        raise RuntimeError(f"{dataset}: no frozen A0 edges")
    dataset_edges["source"] = dataset_edges["source"].astype(int)
    dataset_edges["target"] = dataset_edges["target"].astype(int)
    dataset_edges["base_edge_cost"] = pd.to_numeric(
        dataset_edges["base_edge_cost"], errors="raise"
    )

    detail_rows: list[dict] = []
    edge_rows: list[dict] = []
    summary_rows: list[dict] = []
    representative_rows: list[dict] = []

    for root, root_edges in dataset_edges.groupby("root_id", sort=False):
        root = str(root)
        graph = nx.Graph()
        for row in root_edges.itertuples(index=False):
            u_node, v_node = int(row.source), int(row.target)
            key = (min(u_node, v_node), max(u_node, v_node))
            if graph.has_edge(*key):
                old_cost = float(graph[key[0]][key[1]]["weight"])
                new_cost = float(row.base_edge_cost)
                if abs(old_cost - new_cost) > 1e-12:
                    raise RuntimeError(
                        f"{dataset}/{root}: duplicate edge with conflicting costs {key}"
                    )
            graph.add_edge(key[0], key[1], weight=float(row.base_edge_cost))

        components = sorted(
            nx.connected_components(graph), key=lambda nodes: (min(nodes), len(nodes))
        )
        u_col = f"U_{root}"
        if u_col not in u.columns:
            raise RuntimeError(f"{dataset}/{root}: missing {u_col}")
        u_by_node = dict(zip(u["node_id"], pd.to_numeric(u[u_col], errors="raise")))
        root_detail: list[dict] = []

        for component_id, node_set in enumerate(components):
            nodes = sorted(int(node) for node in node_set)
            subgraph = graph.subgraph(nodes)
            if not nx.is_tree(subgraph):
                raise RuntimeError(
                    f"{dataset}/{root}/component {component_id}: frozen A0 is not a tree"
                )
            component_hash = canonical_hash(
                {"dataset": dataset, "root_cluster": root, "node_ids": nodes}
            )
            mass = float(sum(float(u_by_node.get(node, 0.0)) for node in nodes))
            detail = {
                "root_cluster": root,
                "component_id": component_id,
                "component_hash": component_hash,
                "n_nodes": len(nodes),
                "n_edges": subgraph.number_of_edges(),
                "U_mass": mass,
                "node_ids": "|".join(map(str, nodes)),
                "node_names": "|".join(id_to_name[node] for node in nodes),
                "n_mst_edges": subgraph.number_of_edges(),
                "mst_invariant": subgraph.number_of_edges() == len(nodes) - 1,
            }
            detail_rows.append(detail)
            root_detail.append(detail)
            for source, target, attrs in sorted(
                subgraph.edges(data=True),
                key=lambda item: (min(item[0], item[1]), max(item[0], item[1])),
            ):
                edge_rows.append(
                    {
                        "root_cluster": root,
                        "component_id": component_id,
                        "component_hash": component_hash,
                        "source": min(int(source), int(target)),
                        "target": max(int(source), int(target)),
                        "edge_cost": float(attrs["weight"]),
                    }
                )

        total_mass = float(sum(row["U_mass"] for row in root_detail))
        masses = sorted((row["U_mass"] for row in root_detail), reverse=True)
        summary_rows.append(
            {
                "root_cluster": root,
                "n_nodes": graph.number_of_nodes(),
                "n_edges": graph.number_of_edges(),
                "n_components": len(components),
                "singleton_components": 0,
                "n_mst_edges": graph.number_of_edges(),
                "largest_component_mass_fraction": (
                    masses[0] / total_mass if masses and total_mass > 0 else 0.0
                ),
                "top5_mass_fraction": (
                    sum(masses[:5]) / total_mass if total_mass > 0 else 0.0
                ),
                "top10_mass_fraction": (
                    sum(masses[:10]) / total_mass if total_mass > 0 else 0.0
                ),
                "total_U_mass": total_mass,
                "all_mst_invariants_pass": True,
            }
        )
        representative = max(
            root_detail, key=lambda row: (row["U_mass"], row["n_nodes"], -row["component_id"])
        )
        old = old_representatives[
            (old_representatives["dataset"].astype(str) == dataset)
            & (old_representatives["root_cluster"].astype(str) == root)
        ]
        if len(old) != 1:
            raise RuntimeError(f"{dataset}/{root}: old interpretation label is not unique")
        label_row = old.iloc[0]
        representative_rows.append(
            {
                "dataset": dataset,
                **representative,
                "candidate_process_chinese": label_row["candidate_process_chinese"],
                "interpretation_status": label_row["interpretation_status"],
                "selection_rule": "highest_U_mass_component_within_frozen_A0_root_system",
            }
        )

    detail = pd.DataFrame(detail_rows)
    mst = pd.DataFrame(edge_rows)
    summary = pd.DataFrame(summary_rows)
    detail.to_csv(output_dir / "COMPONENT_DETAIL.csv", index=False)
    mst.to_csv(output_dir / "COMPONENT_MST_EDGES.csv", index=False)
    summary.to_csv(output_dir / "COMPONENT_MST_SUMMARY.csv", index=False)

    frozen_keys = {
        (str(row.root_id), min(int(row.source), int(row.target)), max(int(row.source), int(row.target)))
        for row in dataset_edges.itertuples(index=False)
    }
    materialized_keys = {
        (str(row.root_cluster), int(row.source), int(row.target))
        for row in mst.itertuples(index=False)
    }
    if frozen_keys != materialized_keys:
        raise RuntimeError(f"{dataset}: materialized topology differs from frozen A0")
    audit = {
        "dataset": dataset,
        "frozen_A0_edges": len(frozen_keys),
        "materialized_edges": len(materialized_keys),
        "root_systems": int(dataset_edges["root_id"].nunique()),
        "components": len(detail),
        "topology_identical": True,
        "internal_edges_added": 0,
        "internal_edges_removed": 0,
        "source_A0_sha256": sha256(
            output_dir.parents[1]
            / "v7_8_1_exact_mapping_generic_relation_layer_FROZEN"
            / "A0_TRAJECTORY_EDGES_READONLY.csv"
        ),
    }
    (output_dir / "FROZEN_A0_MATERIALIZATION_AUDIT.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return pd.DataFrame(representative_rows), audit


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument(
        "--release",
        type=Path,
        default=Path("outputs/v7_8_1_exact_mapping_generic_relation_layer_FROZEN"),
    )
    parser.add_argument(
        "--bundle", type=Path, default=Path("NicheForest_v7_4_6_all7_reproduction_bundle")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/v7_8_1_frozen_formal_tree_inputs")
    )
    args = parser.parse_args()

    project = args.project_root.resolve()
    release = args.release if args.release.is_absolute() else project / args.release
    bundle = args.bundle if args.bundle.is_absolute() else project / args.bundle
    output = args.output_dir if args.output_dir.is_absolute() else project / args.output_dir
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    output.mkdir(parents=True)

    a0_path = release / "A0_TRAJECTORY_EDGES_READONLY.csv"
    a0 = pd.read_csv(a0_path)
    old_representatives = pd.read_csv(
        bundle
        / "interpretation_results_all7"
        / "reports"
        / "ALL7_ROOT_HIGHEST_U_MASS_COMPONENTS.csv"
    )
    all_representatives = []
    audits = []
    for dataset in DATASETS:
        reps, audit = build_dataset(
            dataset,
            a0,
            bundle / "reproduced_results_test" / dataset,
            output / dataset,
            old_representatives,
        )
        all_representatives.append(reps)
        audits.append(audit)
        print(
            f"[PASS] {dataset}: roots={audit['root_systems']} "
            f"components={audit['components']} edges={audit['frozen_A0_edges']}",
            flush=True,
        )

    representatives = pd.concat(all_representatives, ignore_index=True)
    representatives.to_csv(
        output / "ALL7_FROZEN_A0_REPRESENTATIVE_COMPONENTS.csv",
        index=False,
        encoding="utf-8-sig",
    )
    final = {
        "release": "V7_8_1_EXACT_MAPPING_GENERIC_RELATION_LAYER_FROZEN",
        "source_A0": str(a0_path),
        "source_A0_sha256": sha256(a0_path),
        "n_root_systems": int(a0[["dataset", "root_id"]].drop_duplicates().shape[0]),
        "n_internal_edges": int(len(a0)),
        "internal_edges_added": 0,
        "internal_edges_removed": 0,
        "datasets": audits,
        "status": "PASS",
    }
    (output / "RUN_STATUS.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[FINAL] V7_8_1_FROZEN_A0_FORMAL_INPUTS_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
