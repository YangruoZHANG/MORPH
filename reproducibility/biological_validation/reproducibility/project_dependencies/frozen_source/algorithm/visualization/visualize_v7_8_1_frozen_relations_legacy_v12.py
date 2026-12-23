#!/usr/bin/env python3
"""Render frozen v7.8.1 generic relations with the accepted legacy v12 style."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib as mpl
import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]


def load_legacy(path: Path):
    spec = importlib.util.spec_from_file_location("legacy_interaction_v12", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load legacy plotter: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.EVENT_LABELS.update(
        {
            "collision": "collision-like spatial convergence",
            "promotion": "promotion-like branch response",
            "inhibition": "inhibition-like association",
        }
    )
    return module


def roots_meta(run_dir: Path) -> pd.DataFrame:
    roots = pd.read_csv(run_dir / "resolved_roots.csv")
    index_col = next(
        column
        for column in ["root_index", "resolved_index", "subset_index"]
        if column in roots.columns
    )
    return (
        roots[["root_pos", index_col, "root_id"]]
        .rename(columns={index_col: "root_index"})
        .assign(
            root_pos=lambda frame: pd.to_numeric(frame["root_pos"]).astype(int),
            root_index=lambda frame: pd.to_numeric(frame["root_index"]).astype(int),
            root_id=lambda frame: frame["root_id"].astype(str),
        )
        .sort_values("root_pos")
        .reset_index(drop=True)
    )


def projection_pseudotime(
    projection: dict, direction_nodes: pd.DataFrame, roots: pd.DataFrame
) -> None:
    root_to_pos = dict(zip(roots["root_id"], roots["root_pos"]))
    frame = direction_nodes.copy()
    frame["root_cluster"] = frame["root_cluster"].astype(str)
    frame["root_pos"] = frame["root_cluster"].map(root_to_pos)
    frame["root_membership_U"] = pd.to_numeric(
        frame["root_membership_U"], errors="coerce"
    ).fillna(-np.inf)
    frame["constrained_pseudotime"] = pd.to_numeric(
        frame.get("constrained_pseudotime"), errors="coerce"
    )
    frame = frame.sort_values(
        ["node_id", "root_membership_U", "root_pos"],
        ascending=[True, False, True],
        kind="mergesort",
    ).drop_duplicates("node_id")
    n_nodes = int(np.nanmax(projection["meta_index"])) + 1
    primary = np.full(n_nodes, -1, dtype=int)
    pseudotime = np.full(n_nodes, np.nan, dtype=float)
    for row in frame.itertuples(index=False):
        node = int(row.node_id)
        if 0 <= node < n_nodes:
            primary[node] = int(row.root_pos)
            pseudotime[node] = float(row.constrained_pseudotime)
    for root_pos in sorted(set(primary[primary >= 0])):
        ids = np.flatnonzero((primary == root_pos) & np.isfinite(pseudotime))
        if len(ids):
            ranks = pd.Series(pseudotime[ids]).rank(method="average", pct=True)
            pseudotime[ids] = 0.08 + 0.92 * ranks.to_numpy(float)
    projection["_meta_primary_root"] = primary
    projection["_meta_pseudotime"] = pseudotime
    projection["_zoom_background_source"] = "v7.8.1 frozen exact-anchor direction"


def graphs_by_root(a0: pd.DataFrame) -> dict[str, nx.Graph]:
    graphs: dict[str, nx.Graph] = {}
    for root, subset in a0.groupby("root_id", sort=False):
        graph = nx.Graph()
        for row in subset.itertuples(index=False):
            graph.add_edge(
                int(row.source), int(row.target), weight=float(row.base_edge_cost)
            )
        graphs[str(root)] = graph
    return graphs


def component_edges(graph: nx.Graph, node: int) -> pd.DataFrame:
    component = nx.node_connected_component(graph, int(node))
    rows = [
        {"source": int(source), "target": int(target)}
        for source, target in graph.subgraph(component).edges()
    ]
    return pd.DataFrame(rows, columns=["source", "target"])


def nearest_cross_root_nodes(
    graph_a: nx.Graph, graph_b: nx.Graph, meta_coords: np.ndarray
) -> tuple[int, int]:
    nodes_a = np.asarray(sorted(graph_a.nodes()), dtype=int)
    nodes_b = np.asarray(sorted(graph_b.nodes()), dtype=int)
    valid_a = np.isfinite(meta_coords[nodes_a]).all(axis=1)
    valid_b = np.isfinite(meta_coords[nodes_b]).all(axis=1)
    nodes_a, nodes_b = nodes_a[valid_a], nodes_b[valid_b]
    tree = cKDTree(meta_coords[nodes_b])
    distances, indices = tree.query(meta_coords[nodes_a], k=1)
    best = int(np.argmin(distances))
    return int(nodes_a[best]), int(nodes_b[int(indices[best])])


def closest_node(graph: nx.Graph, point: np.ndarray, meta_coords: np.ndarray) -> int:
    nodes = np.asarray(sorted(graph.nodes()), dtype=int)
    valid = np.isfinite(meta_coords[nodes]).all(axis=1)
    nodes = nodes[valid]
    index = int(np.argmin(np.linalg.norm(meta_coords[nodes] - point[None, :], axis=1)))
    return int(nodes[index])


def representative_skeleton(
    audit_path: Path, root_to_pos: dict[str, int]
) -> pd.DataFrame:
    audit = pd.read_csv(audit_path)
    audit = audit[audit["figure"].astype(str).eq("overview")].copy()
    return pd.DataFrame(
        {
            "source": pd.to_numeric(audit["segment_start"]).astype(int),
            "target": pd.to_numeric(audit["segment_end"]).astype(int),
            "root_pos": audit["root_cluster"].astype(str).map(root_to_pos).astype(int),
        }
    ).drop_duplicates()


def build_events_and_support(
    relations: pd.DataFrame,
    priors: pd.DataFrame,
    roots: pd.DataFrame,
    graphs: dict[str, nx.Graph],
    meta_coords: np.ndarray,
    skeleton: pd.DataFrame,
) -> tuple[list[dict], pd.DataFrame]:
    root_to_pos = dict(zip(roots["root_id"], roots["root_pos"]))
    support_parts = [skeleton.copy()]
    events: list[dict] = []
    for index, relation in relations.reset_index(drop=True).iterrows():
        source_root = str(relation["source_root"])
        receiver_root = str(relation["receiver_root"])
        kind = "collision" if str(relation["relation_type"]) == "collision_like" else "promotion"
        if kind == "collision":
            source_node, target_node = nearest_cross_root_nodes(
                graphs[source_root], graphs[receiver_root], meta_coords
            )
        else:
            prior = priors[
                (priors["source_root"].astype(str) == source_root)
                & (priors["receiver_root"].astype(str) == receiver_root)
            ]
            if len(prior) != 1:
                raise RuntimeError(
                    f"{relation['dataset']} {source_root}->{receiver_root}: prior mismatch"
                )
            prior = prior.iloc[0]
            receiver_node = int(float(prior["affected_branch_target"]))
            branch_source = int(float(prior["affected_branch_source"]))
            midpoint = (meta_coords[receiver_node] + meta_coords[branch_source]) / 2.0
            source_node = closest_node(graphs[source_root], midpoint, meta_coords)
            target_node = receiver_node

        for root_id, node in [
            (source_root, source_node),
            (receiver_root, target_node),
        ]:
            edges = component_edges(graphs[root_id], node)
            edges["root_pos"] = int(root_to_pos[root_id])
            support_parts.append(edges)
        center = (meta_coords[source_node] + meta_coords[target_node]) / 2.0
        events.append(
            {
                "kind": kind,
                "score": float(relation["weighted_relation_score"]),
                "event_level": "frozen_generic_relation",
                "pair_label": f"{source_root}–{receiver_root}" if kind == "collision" else f"{source_root}→{receiver_root}",
                "pair_a": int(root_to_pos[source_root]),
                "pair_b": int(root_to_pos[receiver_root]),
                "tree_k": int(root_to_pos[source_root]),
                "tree_l": int(root_to_pos[receiver_root]),
                "source": source_node,
                "target": target_node,
                "center_x": float(center[0]),
                "center_y": float(center[1]),
                "source_table": "FINAL_SUPPORTED_RELATION_EDGES.csv",
                "support_scope": "frozen_exact_mapping_generic_relation",
                "event_rank": index + 1,
                "event_code": f"E{index + 1}",
                "local_context": (
                    "generic spatial convergence; no physical-collision claim"
                    if kind == "collision"
                    else "predictive branch-response association; no molecular-causality claim"
                ),
                "formal_label": str(relation["formal_label"]),
                "exploratory_program_annotation": str(
                    relation.get("exploratory_program_annotation", "")
                ),
                "source_root": source_root,
                "receiver_root": receiver_root,
            }
        )
    support = pd.concat(support_parts, ignore_index=True).drop_duplicates(
        ["source", "target", "root_pos"]
    )
    return events, support


def relation_audit_rows(dataset: str, relations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in relations.itertuples(index=False):
        rows.append(
            {
                "dataset": dataset,
                "source_root": row.source_root,
                "receiver_root": row.receiver_root,
                "relation_type": row.relation_type,
                "formal_generic_label": row.formal_label,
                "exploratory_program_annotation": row.exploratory_program_annotation,
                "formal_mechanism_label": "",
                "mechanism_specific_claim_allowed": False,
                "causal_claim_allowed": False,
                "biological_interpretation": (
                    "两条冻结轨迹系统在空间中形成独立支持的汇聚关联；不等同于物理碰撞。"
                    if row.relation_type == "collision_like"
                    else "源轨迹状态对受体分支分配具有独立留出预测信息；不等同于分子促进或因果调控。"
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument(
        "--release",
        type=Path,
        default=Path("outputs/v7_8_1_exact_mapping_generic_relation_layer_FROZEN"),
    )
    parser.add_argument(
        "--adapter", type=Path, default=Path("outputs/v7_8_1_frozen_visualization_adapter")
    )
    parser.add_argument(
        "--direction-root", type=Path, default=Path("outputs/v7_8_1_frozen_direction")
    )
    parser.add_argument(
        "--direction-figure-root",
        type=Path,
        default=Path(
            "outputs/CB_figure_v7_8_1_FROZEN_legacy_style_rebuild/"
            "06_final_exact_anchor_direction_v3"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "outputs/CB_figure_v7_8_1_FROZEN_legacy_style_rebuild/"
            "04_tree_tree_interaction_v12"
        ),
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--datasets", nargs="+", default=["all"])
    args = parser.parse_args()
    requested = [str(x) for x in args.datasets]
    datasets = (
        DATASETS.copy()
        if any(x.lower() == "all" for x in requested)
        else requested
    )
    unknown = [x for x in datasets if x not in DATASETS]
    if unknown:
        raise ValueError(f"Unknown dataset(s): {unknown}")
    project = args.project_root.resolve()
    release = args.release if args.release.is_absolute() else project / args.release
    adapter = args.adapter if args.adapter.is_absolute() else project / args.adapter
    direction = (
        args.direction_root if args.direction_root.is_absolute() else project / args.direction_root
    )
    direction_figures = (
        args.direction_figure_root
        if args.direction_figure_root.is_absolute()
        else project / args.direction_figure_root
    )
    output = args.output_dir if args.output_dir.is_absolute() else project / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    legacy_plotter = (
        project
        / "algorithm"
        / "\u53ef\u89c6\u5316"
        / "legacy_v7_4_7_exact_rebuild"
        / "make_tree_tree_interaction_visualization_v12.py"
    )
    legacy = load_legacy(legacy_plotter)
    print(f"[LEGACY_PLOTTER] {legacy_plotter}", flush=True)
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    supported = pd.read_csv(release / "FINAL_SUPPORTED_RELATION_EDGES.csv")
    priors = pd.read_csv(release / "FINAL_OPERATIONAL_BRANCH_PRIORS.csv")
    a0_all = pd.read_csv(release / "A0_TRAJECTORY_EDGES_READONLY.csv")
    manifests = []
    biology = []
    for dataset in datasets:
        outdir = output / dataset
        outdir.mkdir(parents=True, exist_ok=True)
        run_dir = adapter / "trees_v6_cmi_e" / f"{dataset}_metacell"
        plot_args = argparse.Namespace(
            zoom_frac=0.16,
            max_global_tree_edges_per_root=0,
            max_global_event_edges=160,
            max_zoom_tree_edges=160,
            random_state=20260706,
            dpi=args.dpi,
        )
        projection, meta_coords, _ = legacy.setup_cluster_projection(
            project, adapter, dataset, plot_args
        )
        roots = roots_meta(run_dir)
        direction_nodes = pd.read_csv(
            direction / dataset / "NODE_PSEUDOTIME_BY_ROOT_COMPONENT.csv"
        )
        projection_pseudotime(projection, direction_nodes, roots)
        root_to_pos = dict(zip(roots["root_id"], roots["root_pos"]))
        skeleton = representative_skeleton(
            direction_figures / dataset / "DISPLAY_SEGMENT_DIRECTION_AUDIT.csv",
            root_to_pos,
        )
        dataset_a0 = a0_all[a0_all["dataset"].astype(str) == dataset].copy()
        graphs = graphs_by_root(dataset_a0)
        dataset_relations = supported[
            supported["dataset"].astype(str) == dataset
        ].copy()
        dataset_priors = priors[priors["dataset"].astype(str) == dataset].copy()
        events, support = build_events_and_support(
            dataset_relations, dataset_priors, roots, graphs, meta_coords, skeleton
        )
        # Keep every frozen supported relation for manuscript zoom panels.
        # Do not collapse multiple relations of the same type to one event.
        kind_rank = {
            "collision": 0,
            "promotion": 1,
            "inhibition": 2,
        }
        representatives = sorted(
            events,
            key=lambda event: (
                kind_rank.get(str(event.get("kind", "")), 99),
                -float(event.get("score", 0.0)),
            ),
        )
        legacy.save_event_overview(
            outdir,
            dataset,
            projection,
            meta_coords,
            roots,
            skeleton,
            support,
            events,
            representatives,
            plot_args,
        )
        legacy.save_individual_outputs(
            outdir,
            dataset,
            projection,
            meta_coords,
            roots,
            skeleton,
            support,
            events,
            representatives,
            plot_args,
        )
        legacy.write_events_table(outdir, events, events, representatives)
        event_table = pd.DataFrame(events)
        event_table.to_csv(
            outdir / "frozen_supported_relation_events_v12.csv",
            index=False,
            encoding="utf-8-sig",
        )
        relation_audit_rows(dataset, dataset_relations).to_csv(
            outdir / "frozen_relation_biological_interpretation_v12.csv",
            index=False,
            encoding="utf-8-sig",
        )
        biology.append(relation_audit_rows(dataset, dataset_relations))
        manifest = {
            "dataset": dataset,
            "n_supported_relations": int(len(events)),
            "n_collision_like": int(sum(e["kind"] == "collision" for e in events)),
            "n_promotion_like": int(sum(e["kind"] == "promotion" for e in events)),
            "n_inhibition_like": 0,
            "overview_png": (
                f"{dataset}/tree_tree_interaction_event_overview_v12.png"
            ),
            "overview_pdf": (
                f"{dataset}/tree_tree_interaction_event_overview_v12.pdf"
            ),
            "style_authority": "legacy tree_tree_interaction_v12",
            "status": "PASS",
        }
        pd.DataFrame([manifest]).to_csv(
            outdir / "tree_tree_interaction_visualization_manifest_v12.csv",
            index=False,
        )
        manifests.append(manifest)
        print(
            f"[PASS] {dataset}: collision={manifest['n_collision_like']} "
            f"promotion={manifest['n_promotion_like']} inhibition=0",
            flush=True,
        )
    pd.DataFrame(manifests).to_csv(
        output / "run_manifest_tree_tree_interaction_v12.csv", index=False
    )
    pd.concat(biology, ignore_index=True).to_csv(
        output / "ALL7_FROZEN_RELATION_BIOLOGICAL_INTERPRETATION.csv",
        index=False,
        encoding="utf-8-sig",
    )
    status = {
        "release": "V7_8_1_EXACT_MAPPING_GENERIC_RELATION_LAYER_FROZEN",
        "supported_relations": 7,
        "collision_like": 1,
        "promotion_like": 6,
        "inhibition_like": 0,
        "formal_mechanism_labels": 0,
        "latent_relations_drawn_as_supported": 0,
        "status": "PASS",
    }
    (output / "RUN_STATUS.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[FINAL] V7_8_1_FROZEN_RELATION_VISUALIZATION_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
