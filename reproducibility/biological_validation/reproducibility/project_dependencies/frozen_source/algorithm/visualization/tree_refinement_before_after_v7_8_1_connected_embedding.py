#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Legacy-v6.2 rendering with frozen-A0-connected representative trajectories.

This is a visualization-only adapter.  It deliberately leaves the complete
v7.8.1 A0 forest untouched and changes only two display choices:

1. use the per-dataset UMAP selected against frozen A0 representative
   components; and
2. replace the historical global ``head(48)`` edge sample with one exact-anchor
   connected representative subtree per root.

The before panel uses the same display hub and terminal nodes on the formal
root-supported candidate graph.  The after panel uses paths on the frozen A0
component MST.  Thus both panels are connected and directly comparable.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
LEGACY_DIR = (
    PROJECT
    / "outputs"
    / "CB_figure_v7_8_1_FROZEN_legacy_style_rebuild"
    / "scripts"
    / "source"
)
LEGACY_FILE = LEGACY_DIR / "tree_refinement_before_after_v6_2.py"
if str(LEGACY_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_DIR))
spec = importlib.util.spec_from_file_location("legacy_tree_v6_2_connected", LEGACY_FILE)
if spec is None or spec.loader is None:
    raise ImportError(f"Cannot load legacy renderer: {LEGACY_FILE}")
legacy = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = legacy
spec.loader.exec_module(legacy)
base = legacy.base


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selected_dense_path(project_root: Path, dense_root: Path, dataset: str) -> Path:
    root = dense_root if dense_root.is_absolute() else project_root / dense_root
    path = root / dataset / "raw_cell_dense_coordinates.csv.gz"
    if not path.is_file():
        raise FileNotFoundError(f"{dataset}: selected dense coordinates missing: {path}")
    return path


def metacell_centroids(
    coords: np.ndarray, meta_index: np.ndarray, valid: np.ndarray, n_nodes: int
) -> np.ndarray:
    frame = pd.DataFrame(
        {
            "meta_index": meta_index[valid],
            "x": coords[valid, 0],
            "y": coords[valid, 1],
        }
    )
    result = (
        frame.groupby("meta_index")[["x", "y"]]
        .mean()
        .reindex(range(n_nodes))
        .to_numpy(float)
    )
    if not np.isfinite(result).all():
        raise ValueError("Selected UMAP has incomplete metacell centroids")
    return result


def graph_from_edges(edges: pd.DataFrame) -> nx.Graph:
    graph = nx.Graph()
    for row in edges.itertuples(index=False):
        weight = float(getattr(row, "edge_cost", 1.0))
        if not np.isfinite(weight) or weight <= 0:
            weight = 1.0
        graph.add_edge(int(row.source), int(row.target), weight=weight)
    return graph


def select_diverse_terminals(
    graph: nx.Graph, hub: int, max_terminals: int
) -> tuple[list[int], dict[int, list[int]]]:
    lengths, paths = nx.single_source_dijkstra(graph, hub, weight="weight")
    leaves = [int(node) for node, degree in graph.degree if degree == 1 and int(node) != hub]
    if not leaves:
        leaves = [int(node) for node in graph.nodes if int(node) != hub]
    leaves.sort(key=lambda node: (-float(lengths.get(node, -np.inf)), node))
    if not leaves:
        return [], paths

    # Farthest-first branch selection: after the first distal tip, favour tips
    # whose path contributes the most previously unseen edges.  This avoids
    # selecting four almost identical leaves from one tiny terminal fan.
    selected: list[int] = []
    covered: set[tuple[int, int]] = set()
    remaining = leaves.copy()
    while remaining and len(selected) < max_terminals:
        def gain(node: int) -> tuple[int, float, int]:
            path = paths.get(node, [hub, node])
            edges = {
                (min(int(a), int(b)), max(int(a), int(b)))
                for a, b in zip(path[:-1], path[1:])
            }
            return (len(edges - covered), float(lengths.get(node, 0.0)), -node)

        tip = max(remaining, key=gain)
        selected.append(tip)
        path = paths.get(tip, [hub, tip])
        covered.update(
            (min(int(a), int(b)), max(int(a), int(b)))
            for a, b in zip(path[:-1], path[1:])
        )
        remaining.remove(tip)
    return selected, paths


def union_paths(
    graph: nx.Graph, hub: int, terminals: list[int]
) -> tuple[set[tuple[int, int]], list[int]]:
    selected: set[tuple[int, int]] = set()
    reached: list[int] = []
    for terminal in terminals:
        if hub not in graph or terminal not in graph:
            continue
        try:
            path = nx.shortest_path(graph, hub, terminal, weight="weight")
        except nx.NetworkXNoPath:
            continue
        reached.append(int(terminal))
        selected.update(
            (min(int(a), int(b)), max(int(a), int(b)))
            for a, b in zip(path[:-1], path[1:])
        )
    return selected, reached


def edge_frame_from_keys(
    source: pd.DataFrame,
    keys: set[tuple[int, int]],
    root_pos: int,
    root_id: str,
) -> pd.DataFrame:
    if not keys:
        return pd.DataFrame(columns=["source", "target", "root_pos", "root_id"])
    frame = source.copy()
    frame["_a"] = np.minimum(frame["source"].astype(int), frame["target"].astype(int))
    frame["_b"] = np.maximum(frame["source"].astype(int), frame["target"].astype(int))
    keep = [(int(a), int(b)) in keys for a, b in zip(frame["_a"], frame["_b"])]
    frame = frame.loc[keep].drop(columns=["_a", "_b"]).copy()
    frame["root_pos"] = int(root_pos)
    frame["root_id"] = str(root_id)
    return base.standardize_edges(frame)


def choose_display_hub(
    graph: nx.Graph,
    root_id: str,
    anchors: pd.DataFrame,
    node_to_id: dict[str, int],
    u: pd.DataFrame,
) -> tuple[int, bool]:
    root_anchors = anchors[anchors["root_cluster"].astype(str) == str(root_id)].copy()
    root_anchors["node_id"] = root_anchors["anchor_metacell"].astype(str).map(node_to_id)
    root_anchors = root_anchors.dropna(subset=["node_id"])
    root_anchors["node_id"] = root_anchors["node_id"].astype(int)
    root_anchors = root_anchors[root_anchors["node_id"].isin(graph.nodes)]
    if not root_anchors.empty:
        root_anchors["cluster_mass_weight"] = pd.to_numeric(
            root_anchors["cluster_mass_weight"], errors="coerce"
        ).fillna(0.0)
        row = root_anchors.sort_values(
            ["cluster_mass_weight", "node_id"], ascending=[False, True]
        ).iloc[0]
        return int(row["node_id"]), True
    u_col = f"U_{root_id}"
    values = (
        u.set_index("node_id")[u_col].to_dict()
        if u_col in u.columns
        else {}
    )
    return max(graph.nodes, key=lambda node: (float(values.get(int(node), 0.0)), -int(node))), False


def build_connected_display(
    project_root: Path,
    final_root: Path,
    dataset: str,
    roots: pd.DataFrame,
    max_terminals: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    formal_dir = project_root / "outputs" / "v7_8_1_frozen_formal_tree_inputs" / dataset
    representative = pd.read_csv(
        project_root
        / "outputs"
        / "v7_8_1_frozen_formal_tree_inputs"
        / "ALL7_FROZEN_A0_REPRESENTATIVE_COMPONENTS.csv"
    )
    representative = representative[representative["dataset"].astype(str) == dataset]
    mst = pd.read_csv(formal_dir / "COMPONENT_MST_EDGES.csv")
    anchors = pd.read_csv(formal_dir / "ROOT_ANCHOR_SETS.csv")
    u = pd.read_csv(formal_dir / "U_BY_NODE.csv")
    node_to_id = dict(zip(u["node_name"].astype(str), u["node_id"].astype(int)))

    after_dir = base.resolve_run_dir(project_root, final_root, "trees_v6_cmi_e", dataset)
    candidate_path = after_dir / "root_supported_candidate_edges.csv"
    if not candidate_path.is_file():
        raise FileNotFoundError(f"{dataset}: missing formal root-supported candidates")
    candidate = base.standardize_edges(pd.read_csv(candidate_path))

    before_parts: list[pd.DataFrame] = []
    after_parts: list[pd.DataFrame] = []
    display_roots: list[dict] = []
    audit_rows: list[dict] = []
    # Read the frozen adapter roots directly.  The legacy context concatenates
    # candidate-figure roots first and can therefore preserve generic R0/R1
    # labels when dropping duplicate root positions.
    resolved_roots = base.load_roots(after_dir, candidate)
    root_lookup = {
        str(row.root_id): int(row.root_pos)
        for row in resolved_roots.itertuples(index=False)
        if int(row.root_pos) >= 0
    }
    for rep in representative.itertuples(index=False):
        root_id = str(rep.root_cluster)
        if root_id not in root_lookup:
            raise ValueError(f"{dataset}: representative root {root_id} absent from adapter roots")
        root_pos = root_lookup[root_id]
        component_id = int(rep.component_id)
        after_full = mst[
            (mst["root_cluster"].astype(str) == root_id)
            & (mst["component_id"].astype(int) == component_id)
        ].copy()
        after_graph = graph_from_edges(after_full)
        if after_graph.number_of_nodes() == 0:
            node_ids = [int(x) for x in str(rep.node_ids).split("|") if x]
            after_graph.add_nodes_from(node_ids)
        hub, hub_is_exact_anchor = choose_display_hub(
            after_graph, root_id, anchors, node_to_id, u
        )
        terminals, _ = select_diverse_terminals(after_graph, hub, max_terminals)
        after_keys, after_reached = union_paths(after_graph, hub, terminals)
        after_display = edge_frame_from_keys(after_full, after_keys, root_pos, root_id)

        component_nodes = set(int(node) for node in after_graph.nodes)
        before_full = candidate[
            (candidate["root_pos"].astype(int) == root_pos)
            & candidate["source"].astype(int).isin(component_nodes)
            & candidate["target"].astype(int).isin(component_nodes)
        ].copy()
        before_graph = graph_from_edges(before_full)
        before_keys, before_reached = union_paths(before_graph, hub, terminals)
        # A formal MST edge is necessarily a valid candidate edge.  If a legacy
        # adapter omitted candidate metadata, add only those exact formal path
        # edges needed to keep the before display connected and record it.
        fallback_keys = after_keys - before_keys
        if fallback_keys:
            fallback = edge_frame_from_keys(after_full, fallback_keys, root_pos, root_id)
            fallback["display_candidate_metadata_fallback"] = True
            before_display = pd.concat(
                [edge_frame_from_keys(before_full, before_keys, root_pos, root_id), fallback],
                ignore_index=True,
                sort=False,
            )
        else:
            before_display = edge_frame_from_keys(before_full, before_keys, root_pos, root_id)

        before_parts.append(before_display)
        after_parts.append(after_display)
        display_roots.append(
            {"root_pos": root_pos, "root_index": hub, "root_id": root_id}
        )
        before_graph_display = graph_from_edges(before_display)
        after_graph_display = graph_from_edges(after_display)
        audit_rows.append(
            {
                "dataset": dataset,
                "root_pos": root_pos,
                "root_id": root_id,
                "component_id": component_id,
                "component_hash": str(rep.component_hash),
                "formal_component_nodes": int(rep.n_nodes),
                "formal_component_edges": int(rep.n_edges),
                "display_hub_node": hub,
                "display_hub_is_exact_anchor": bool(hub_is_exact_anchor),
                "requested_terminals": "|".join(map(str, terminals)),
                "before_reached_terminals": "|".join(map(str, before_reached)),
                "after_reached_terminals": "|".join(map(str, after_reached)),
                "before_display_edges": int(len(before_display)),
                "after_display_edges": int(len(after_display)),
                "before_display_connected": bool(
                    before_graph_display.number_of_nodes() <= 1
                    or nx.is_connected(before_graph_display)
                ),
                "after_display_connected": bool(
                    after_graph_display.number_of_nodes() <= 1
                    or nx.is_connected(after_graph_display)
                ),
                "candidate_metadata_fallback_edges": int(len(fallback_keys)),
                "selection_rule": "highest_U_mass_component_exact_anchor_to_diverse_distal_tips",
                "visualization_only": True,
            }
        )
    before = pd.concat(before_parts, ignore_index=True, sort=False)
    after = pd.concat(after_parts, ignore_index=True, sort=False)
    return before, after, pd.DataFrame(display_roots), pd.DataFrame(audit_rows)


_legacy_builder = legacy.build_current_formal_context


def build_current_formal_context(
    project_root: Path,
    final_root: Path,
    dataset: str,
    args,
):
    _, _, context = _legacy_builder(project_root, final_root, dataset, args)

    data_dir = (
        project_root
        / "NicheForest_v7_4_6_all7_reproduction_bundle"
        / "data"
        / dataset
    )
    mapping = pd.read_csv(data_dir / "cell_to_metacell.csv").sort_values(
        "cell_index"
    ).reset_index(drop=True)
    nodes = pd.read_csv(data_dir / "biological_node_domains.csv").sort_values(
        "node_id"
    )
    node_names = nodes["node_name"].astype(str).tolist()
    name_to_index = {name: index for index, name in enumerate(node_names)}
    meta_index = (
        mapping["metacell_id"].astype(str).map(name_to_index).fillna(-1).to_numpy(int)
    )
    valid = meta_index >= 0
    dense_path = selected_dense_path(project_root, args.dense_root, dataset)
    dense = pd.read_csv(dense_path, usecols=["umap_1", "umap_2"])
    umap = dense[["umap_1", "umap_2"]].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(float)
    if len(umap) != len(mapping):
        raise ValueError(f"{dataset}: selected UMAP and formal cell mapping differ")
    meta_umap = metacell_centroids(umap, meta_index, valid, len(node_names))

    before, after, roots, connected_audit = build_connected_display(
        project_root, final_root, dataset, context["roots"], max_terminals=4
    )
    changes = base.compute_edge_changes(before, after)
    audit = base.audit_table(before, after, changes).assign(dataset=dataset)
    audit["root_pos"] = (
        audit["root"].astype(str).str.extract(r"(\d+)", expand=False).astype(int)
    )
    audit = audit.merge(
        connected_audit[
            [
                "root_pos",
                "component_id",
                "formal_component_nodes",
                "formal_component_edges",
                "display_hub_node",
                "display_hub_is_exact_anchor",
                "before_display_edges",
                "after_display_edges",
                "before_display_connected",
                "after_display_connected",
                "candidate_metadata_fallback_edges",
                "selection_rule",
                "visualization_only",
            ]
        ],
        on="root_pos",
        how="left",
        validate="one_to_one",
    )
    audit["selected_umap_source"] = str(dense_path)
    audit["selected_umap_sha256"] = sha256_file(dense_path)
    audit["frozen_A0_modified"] = False

    context.update(
        {
            "bg_coords": umap,
            "meta_umap": meta_umap,
            "bg_coords_umap": umap,
            "meta_umap_dual": meta_umap,
            "roots": roots,
            "before": before,
            "after": after,
            "changes": changes,
            "before_source": "formal root-supported candidate graph; connected display paths",
            "after_source": "frozen A0 representative component; connected display paths",
        }
    )
    out_root = args.out_root if args.out_root.is_absolute() else project_root / args.out_root
    dataset_dir = out_root / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    connected_audit.to_csv(
        dataset_dir / "connected_representative_display_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return None, audit, context


legacy.build_current_formal_context = build_current_formal_context


_legacy_overview = legacy.build_overview_dualspace
_legacy_rootsheet = legacy.build_rootwise_sheet_dualspace


def build_overview_dualspace(dataset: str, context: dict, audit: pd.DataFrame, args):
    fig = _legacy_overview(dataset, context, audit, args)
    axes = fig.axes
    replacement = {
        0: "A  UMAP · candidate paths",
        1: "B  UMAP · frozen A0 subtree",
        2: "C  UMAP · edge changes",
        3: "E  Spatial · candidate paths",
        4: "F  Spatial · frozen A0 subtree",
        5: "G  Spatial · edge changes",
        6: "D  Connected-display audit",
    }
    for index, title in replacement.items():
        if index < len(axes):
            axes[index].set_title(title, loc="left", fontsize=11.2, weight="semibold")
    if fig._suptitle is not None:
        fig._suptitle.set_text(
            f"{dataset}: connected representative paths before and after frozen A0 MST"
        )
    fig.text(
        0.012,
        0.029,
        "Display rule: highest-U formal component per root; exact-anchor-to-distal-tip connected paths. "
        "Complete frozen A0 forest is unchanged.",
        fontsize=7.5,
        color=base.TEXT_GREY,
    )
    return fig


def build_rootwise_sheet_dualspace(*args, **kwargs):
    fig = _legacy_rootsheet(*args, **kwargs)
    dataset = str(args[0]) if args else "dataset"
    if fig._suptitle is not None:
        fig._suptitle.set_text(
            f"{dataset}: root-wise connected representative paths before and after frozen A0 MST"
        )
    fig.text(
        0.012,
        0.027,
        "Every displayed root path is topologically connected to the plotted exact-anchor star; "
        "the selection is visualization-only.",
        fontsize=7.4,
        color=base.TEXT_GREY,
    )
    return fig


legacy.build_overview_dualspace = build_overview_dualspace
legacy.build_rootwise_sheet_dualspace = build_rootwise_sheet_dualspace


if __name__ == "__main__":
    legacy.main()
