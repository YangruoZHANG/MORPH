#!/usr/bin/env python
"""Truth-first audit for cross-tree relations on the frozen NicheForest inputs.

This audit deliberately separates three evidence levels:

1. Structural overlap on the relation-modifier-free v7.4.6 forest.
2. Statistical spatial support from stratified kNN permutation tests.
3. Mechanistic promotion/inhibition, which is never assigned without an
   independent directed molecular-response analysis.

The script is read-only with respect to all existing formal outputs.  It does
not alter roots, Markov membership, candidate edges, components, MSTs,
direction, pseudotime, thresholds, or biological labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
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
EPS = 1e-12


@dataclass
class DatasetInputs:
    dataset: str
    roots: list[str]
    nodes: pd.DataFrame
    a_raw: np.ndarray
    u: np.ndarray
    base_mst: pd.DataFrame
    relation_mst: pd.DataFrame
    candidate_edges: pd.DataFrame
    anchors: pd.DataFrame


def canonical_json_hash(payload: object) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def edge_key(source: int, target: int) -> tuple[int, int]:
    return (source, target) if source < target else (target, source)


def bh_adjust(values: pd.Series) -> pd.Series:
    p = pd.to_numeric(values, errors="coerce").to_numpy(float)
    out = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return pd.Series(out, index=values.index)
    order = valid[np.argsort(p[valid], kind="stable")]
    adjusted = p[order] * len(valid) / np.arange(1, len(valid) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out[order] = np.minimum(adjusted, 1.0)
    return pd.Series(out, index=values.index)


def normalise_graph_distance(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    result = np.zeros_like(values)
    if not finite.any():
        return result
    lo = float(np.min(values[finite]))
    hi = float(np.max(values[finite]))
    if hi > lo:
        result[finite] = (values[finite] - lo) / (hi - lo)
    result[~finite] = 1.0
    return result


def load_dataset(project: Path, dataset: str) -> DatasetInputs:
    bundle = project / "NicheForest_v7_4_6_all7_reproduction_bundle"
    base = bundle / "reproduced_results_test" / dataset
    relation = project / "outputs" / "v7_4_7_0_all7_relation_aware_FINAL" / "trees" / dataset
    data = bundle / "data" / dataset

    a_frame = pd.read_csv(base / "A_RAW_BY_NODE.csv")
    u_frame = pd.read_csv(base / "U_BY_NODE.csv")
    roots = [column.removeprefix("A_raw_") for column in a_frame if column.startswith("A_raw_")]
    nodes = a_frame[["node_id", "node_name"]].copy()
    nodes["node_id"] = pd.to_numeric(nodes["node_id"], errors="raise").astype(int)
    nodes = nodes.sort_values("node_id", kind="stable").reset_index(drop=True)
    if not np.array_equal(nodes["node_id"].to_numpy(), np.arange(len(nodes))):
        raise ValueError(f"{dataset}: node_id must be contiguous and zero based")

    a_raw = np.column_stack(
        [
            pd.to_numeric(a_frame[f"A_raw_{root}"], errors="coerce")
            .fillna(0.0)
            .to_numpy(float)
            for root in roots
        ]
    )
    u = np.column_stack(
        [
            pd.to_numeric(u_frame[f"U_{root}"], errors="coerce")
            .fillna(0.0)
            .to_numpy(float)
            for root in roots
        ]
    )
    return DatasetInputs(
        dataset=dataset,
        roots=roots,
        nodes=nodes,
        a_raw=a_raw,
        u=u,
        base_mst=pd.read_csv(base / "COMPONENT_MST_EDGES.csv"),
        relation_mst=pd.read_csv(relation / "COMPONENT_MST_EDGES.csv"),
        candidate_edges=pd.read_csv(data / "candidate_graph_edges.csv"),
        anchors=pd.read_csv(base / "ROOT_ANCHOR_SETS.csv"),
    )


def graph_distances(inputs: DatasetInputs) -> np.ndarray:
    edges = inputs.candidate_edges
    source = pd.to_numeric(edges["source"], errors="raise").astype(int).to_numpy()
    target = pd.to_numeric(edges["target"], errors="raise").astype(int).to_numpy()
    weight = pd.to_numeric(edges["d_global"], errors="coerce").to_numpy(float)
    positive = weight[np.isfinite(weight) & (weight > 0)]
    fallback = float(np.median(positive)) if len(positive) else 1.0
    weight = np.where(np.isfinite(weight) & (weight > 0), weight, fallback)
    graph = coo_matrix(
        (
            np.concatenate([weight, weight]),
            (
                np.concatenate([source, target]),
                np.concatenate([target, source]),
            ),
        ),
        shape=(len(inputs.nodes), len(inputs.nodes)),
    ).tocsr()
    name_to_index = dict(
        zip(inputs.nodes["node_name"].astype(str), inputs.nodes["node_id"].astype(int))
    )
    columns = []
    for root in inputs.roots:
        anchor_indices = (
            inputs.anchors.loc[
                inputs.anchors["root_cluster"].astype(str) == root, "anchor_metacell"
            ]
            .astype(str)
            .map(name_to_index)
            .dropna()
            .astype(int)
            .unique()
        )
        if not len(anchor_indices):
            raise ValueError(f"{inputs.dataset}/{root}: exact anchors do not map to nodes")
        distance = dijkstra(graph, directed=False, indices=anchor_indices, min_only=True)
        columns.append(normalise_graph_distance(np.asarray(distance, dtype=float)))
    return np.column_stack(columns)


def root_edge_sets(frame: pd.DataFrame, roots: list[str]) -> dict[str, set[tuple[int, int]]]:
    result: dict[str, set[tuple[int, int]]] = {}
    for root in roots:
        subset = frame.loc[frame["root_cluster"].astype(str) == root]
        result[root] = {
            edge_key(int(row.source), int(row.target))
            for row in subset.itertuples(index=False)
        }
    return result


def root_node_sets(
    edge_sets: dict[str, set[tuple[int, int]]],
    anchors: pd.DataFrame,
    nodes: pd.DataFrame,
) -> dict[str, set[int]]:
    name_to_index = dict(zip(nodes["node_name"].astype(str), nodes["node_id"].astype(int)))
    result: dict[str, set[int]] = {}
    for root, edges in edge_sets.items():
        values = {node for edge in edges for node in edge}
        values.update(
            anchors.loc[anchors["root_cluster"].astype(str) == root, "anchor_metacell"]
            .astype(str)
            .map(name_to_index)
            .dropna()
            .astype(int)
            .tolist()
        )
        result[root] = values
    return result


def topology_audit(inputs: DatasetInputs) -> pd.DataFrame:
    base = root_edge_sets(inputs.base_mst, inputs.roots)
    relation = root_edge_sets(inputs.relation_mst, inputs.roots)
    rows = []
    for root in inputs.roots:
        union = base[root] | relation[root]
        intersection = base[root] & relation[root]
        added = relation[root] - base[root]
        removed = base[root] - relation[root]
        rows.append(
            {
                "dataset": inputs.dataset,
                "root_cluster": root,
                "n_base_edges": len(base[root]),
                "n_relation_aware_edges": len(relation[root]),
                "n_added_by_relation_modifiers": len(added),
                "n_removed_by_relation_modifiers": len(removed),
                "edge_jaccard": len(intersection) / len(union) if union else 1.0,
                "edge_change_fraction": len(added | removed) / len(union) if union else 0.0,
                "relation_modifier_changed_topology": bool(added or removed),
                "circular_validation_risk_if_relation_aware_tree_used_for_discovery": bool(
                    added or removed
                ),
            }
        )
    return pd.DataFrame(rows)


def metacell_number(value: object) -> float:
    match = re.search(r"(\d+)$", str(value))
    return float(int(match.group(1))) if match else math.nan


def majority(series: pd.Series) -> object:
    values = series.dropna().astype(str)
    if values.empty:
        return "unknown"
    counts = values.value_counts()
    return str(sorted(counts[counts == counts.max()].index)[0])


def canonical_cell_id(value: object) -> str:
    text = str(value).strip()
    if re.fullmatch(r"\d+\.0", text):
        text = text[:-2]
    return text


def load_spatial_metadata(project: Path, inputs: DatasetInputs) -> pd.DataFrame:
    path = (
        project
        / "data"
        / "raw_cell_dense_embedding_bundle"
        / inputs.dataset
        / "raw_cell_dense_coordinates.csv.gz"
    )
    raw = pd.read_csv(path)
    mapping_path = (
        project
        / "NicheForest_v7_4_6_all7_reproduction_bundle"
        / "data"
        / inputs.dataset
        / "cell_to_metacell.csv"
    )
    mapping = pd.read_csv(mapping_path, usecols=["cell_name", "metacell_id"])
    raw["_cell_key"] = raw["cell_id"].map(canonical_cell_id)
    mapping["_cell_key"] = mapping["cell_name"].map(canonical_cell_id)
    if mapping["_cell_key"].duplicated().any():
        mapping = mapping.drop_duplicates("_cell_key", keep="first")
    raw = raw.merge(
        mapping[["_cell_key", "metacell_id"]],
        on="_cell_key",
        how="left",
        validate="many_to_one",
    )
    node_lookup = dict(
        zip(inputs.nodes["node_name"].astype(str), inputs.nodes["node_id"].astype(int))
    )
    raw["node_id"] = raw["metacell_id"].astype(str).map(node_lookup)
    raw = raw.dropna(subset=["node_id", "spatial_1", "spatial_2"]).copy()
    raw["node_id"] = raw["node_id"].astype(int)
    metadata_columns = [
        column
        for column in [
            "sample",
            "slice",
            "batch",
            "perturbation",
            "cell_type_coarse",
            "cell_type",
        ]
        if column in raw
    ]
    aggregation: dict[str, object] = {
        "spatial_1": "median",
        "spatial_2": "median",
        "cell_id": "size",
    }
    aggregation.update({column: majority for column in metadata_columns})
    meta = raw.groupby("node_id", sort=False).agg(aggregation).reset_index()
    meta = meta.rename(columns={"cell_id": "n_cells"})
    all_nodes = inputs.nodes[["node_id"]].merge(meta, on="node_id", how="left")
    return all_nodes


def spatial_neighbor_edges(
    metadata: pd.DataFrame, k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series]:
    valid = metadata[["spatial_1", "spatial_2"]].notna().all(axis=1).to_numpy()
    available_group_columns = [
        column
        for column in ["sample", "slice"]
        if column in metadata and metadata[column].astype(str).nunique(dropna=True) > 1
    ]
    if available_group_columns:
        neighbor_group = metadata[available_group_columns].fillna("unknown").astype(str).agg("|".join, axis=1)
    else:
        neighbor_group = pd.Series("all", index=metadata.index)

    edges: set[tuple[int, int]] = set()
    local_density = np.full(len(metadata), np.nan)
    for _, indices in neighbor_group[valid].groupby(neighbor_group[valid], sort=False).groups.items():
        ids = np.asarray(list(indices), dtype=int)
        if len(ids) < 2:
            continue
        coords = metadata.loc[ids, ["spatial_1", "spatial_2"]].to_numpy(float)
        n_neighbors = min(k + 1, len(ids))
        distances, neighbors = cKDTree(coords).query(coords, k=n_neighbors)
        if n_neighbors == 2:
            distances = distances[:, None] if distances.ndim == 1 else distances
            neighbors = neighbors[:, None] if neighbors.ndim == 1 else neighbors
        local_density[ids] = np.nanmedian(distances[:, 1:], axis=1)
        for row_position, node in enumerate(ids):
            for neighbor_position in np.atleast_1d(neighbors[row_position])[1:]:
                other = int(ids[int(neighbor_position)])
                if int(node) != other:
                    edges.add(edge_key(int(node), other))
    ordered = np.asarray(sorted(edges), dtype=int)
    if not len(ordered):
        return np.array([], dtype=int), np.array([], dtype=int), local_density, neighbor_group
    return ordered[:, 0], ordered[:, 1], local_density, neighbor_group


def permutation_groups(
    metadata: pd.DataFrame,
    neighbor_group: pd.Series,
    local_density: np.ndarray,
    minimum_group_size: int,
) -> list[np.ndarray]:
    compartment_column = next(
        (
            column
            for column in ["cell_type_coarse", "cell_type"]
            if column in metadata and metadata[column].astype(str).nunique(dropna=True) > 1
        ),
        None,
    )
    density_bin = pd.Series("all", index=metadata.index)
    density_values = pd.Series(local_density, index=metadata.index)
    for _, indices in neighbor_group.groupby(neighbor_group, sort=False).groups.items():
        values = density_values.loc[indices]
        finite = values[np.isfinite(values)]
        if len(finite) >= 3 * minimum_group_size and finite.nunique() >= 3:
            density_bin.loc[finite.index] = pd.qcut(
                finite.rank(method="first"), q=3, labels=["dense", "middle", "sparse"]
            ).astype(str)

    groups: list[np.ndarray] = []
    for sample_value, sample_indices in neighbor_group.groupby(neighbor_group, sort=False).groups.items():
        sample_ids = np.asarray(list(sample_indices), dtype=int)
        if compartment_column is None:
            compartment = pd.Series("all", index=sample_ids)
        else:
            compartment = (
                metadata.loc[sample_ids, compartment_column].fillna("unknown").astype(str)
            )
        provisional: list[np.ndarray] = []
        for _, compartment_indices in compartment.groupby(compartment, sort=False).groups.items():
            comp_ids = np.asarray(list(compartment_indices), dtype=int)
            if len(comp_ids) < minimum_group_size:
                continue
            density = density_bin.loc[comp_ids]
            density_groups = [
                np.asarray(list(values), dtype=int)
                for _, values in density.groupby(density, sort=False).groups.items()
            ]
            if density_groups and all(len(values) >= minimum_group_size for values in density_groups):
                provisional.extend(density_groups)
            else:
                provisional.append(comp_ids)
        covered = {int(value) for group in provisional for value in group}
        leftovers = np.asarray([value for value in sample_ids if int(value) not in covered], dtype=int)
        if len(leftovers):
            if provisional:
                provisional[0] = np.concatenate([provisional[0], leftovers])
            else:
                provisional = [sample_ids]
        groups.extend(provisional)
    return [group for group in groups if len(group)]


def contact_matrix(a_raw: np.ndarray, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    if not len(source):
        return np.full((a_raw.shape[1], a_raw.shape[1]), np.nan)
    forward = a_raw[source].T @ a_raw[target]
    reverse = a_raw[target].T @ a_raw[source]
    return (forward + reverse) / (2.0 * len(source))


def spatial_permutation_audit(
    project: Path,
    inputs: DatasetInputs,
    permutations: int,
    k: int,
    minimum_group_size: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    metadata = load_spatial_metadata(project, inputs)
    source, target, local_density, neighbor_group = spatial_neighbor_edges(metadata, k)
    groups = permutation_groups(metadata, neighbor_group, local_density, minimum_group_size)
    observed = contact_matrix(inputs.a_raw, source, target)
    rng = np.random.default_rng(seed)
    null_sum = np.zeros_like(observed)
    null_sum_sq = np.zeros_like(observed)
    exceed = np.zeros_like(observed, dtype=int)
    base_indices = np.arange(len(metadata))
    for _ in range(permutations):
        permuted_indices = base_indices.copy()
        for group in groups:
            permuted_indices[group] = rng.permutation(group)
        null = contact_matrix(inputs.a_raw[permuted_indices], source, target)
        null_sum += null
        null_sum_sq += null * null
        exceed += null >= observed
    null_mean = null_sum / max(permutations, 1)
    null_variance = np.maximum(null_sum_sq / max(permutations, 1) - null_mean**2, 0.0)
    null_sd = np.sqrt(null_variance)
    rows = []
    for k_pos, l_pos in combinations(range(len(inputs.roots)), 2):
        mean = float(null_mean[k_pos, l_pos])
        sd = float(null_sd[k_pos, l_pos])
        value = float(observed[k_pos, l_pos])
        rows.append(
            {
                "dataset": inputs.dataset,
                "root_a": inputs.roots[k_pos],
                "root_b": inputs.roots[l_pos],
                "observed_weighted_cross_tree_knn_contact": value,
                "null_mean": mean,
                "null_sd": sd,
                "spatial_enrichment_ratio": value / mean if mean > EPS else math.nan,
                "spatial_z_score": (value - mean) / sd if sd > EPS else math.nan,
                "permutation_p_greater": (int(exceed[k_pos, l_pos]) + 1)
                / (permutations + 1),
                "n_permutations": permutations,
                "knn_k": k,
                "n_spatial_edges": len(source),
                "n_permutation_strata": len(groups),
                "coordinate_coverage": float(
                    metadata[["spatial_1", "spatial_2"]].notna().all(axis=1).mean()
                ),
            }
        )
    provenance = {
        "dataset": inputs.dataset,
        "n_nodes": len(metadata),
        "n_spatial_edges": len(source),
        "n_permutation_strata": len(groups),
        "neighbor_blocking": "sample+slice when present",
        "permutation_blocking": "sample/slice + compartment + density tertile, with deterministic small-stratum fallback",
        "weighted_statistic": "symmetric cross-root A_raw product over real-coordinate kNN edges",
    }
    return pd.DataFrame(rows), provenance


def load_current_process_profiles(
    project: Path,
    inputs: DatasetInputs,
    node_sets: dict[str, set[int]],
) -> pd.DataFrame:
    source = (
        project
        / "outputs"
        / "tme_v7_4_3_5_component_local_origin_all7"
        / inputs.dataset
    )
    score_path = source / "process_program_scores.csv"
    availability_path = source / "process_program_availability.csv"
    root_label_path = (
        project
        / "outputs"
        / "tme_v7_4_7_0_all7_postfreeze_tree_interpretation"
        / "ALL7_ROOT_BIOLOGICAL_INTERPRETATION.csv"
    )
    if not score_path.is_file() or not availability_path.is_file():
        return pd.DataFrame()
    scores = pd.read_csv(score_path)
    availability = pd.read_csv(availability_path)
    available_programs = availability.loc[
        availability["program_available"].astype(bool), "program"
    ].astype(str)
    program_columns = [
        f"program__{program}"
        for program in available_programs
        if f"program__{program}" in scores
    ]
    scores = inputs.nodes.merge(scores, on=["node_id", "node_name"], how="left")
    labels = pd.read_csv(root_label_path)
    labels = labels.loc[labels["dataset"].astype(str) == inputs.dataset].copy()
    label_by_root = labels.set_index("root_cluster").to_dict("index")

    centroids: dict[str, np.ndarray] = {}
    for root in inputs.roots:
        ids = sorted(node_sets[root])
        values = scores.loc[ids, program_columns].to_numpy(float)
        centroids[root] = np.nanmean(values, axis=0) if len(values) else np.array([])

    rows = []
    for root_a, root_b in combinations(inputs.roots, 2):
        left = np.nan_to_num(centroids[root_a], nan=0.0)
        right = np.nan_to_num(centroids[root_b], nan=0.0)
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        cosine = float(np.dot(left, right) / denominator) if denominator > EPS else math.nan
        distance = 1.0 - cosine if np.isfinite(cosine) else math.nan
        difference = np.abs(left - right)
        maximum = float(np.max(difference)) if len(difference) else math.nan
        top_program = (
            program_columns[int(np.argmax(difference))].removeprefix("program__")
            if len(difference)
            else ""
        )
        info_a = label_by_root.get(root_a, {})
        info_b = label_by_root.get(root_b, {})
        evidence_ok = (
            info_a.get("evidence_status") == "multi_gene_program_supported"
            and info_b.get("evidence_status") == "multi_gene_program_supported"
        )
        distinct = bool(
            evidence_ok
            and np.isfinite(distance)
            and distance >= 0.25
            and maximum >= 0.50
        )
        compartment_a = str(info_a.get("cellular_compartment", "unresolved"))
        compartment_b = str(info_b.get("cellular_compartment", "unresolved"))
        process_a = str(info_a.get("biological_process", "unresolved"))
        process_b = str(info_b.get("biological_process", "unresolved"))
        same_family = (
            not distinct
            and compartment_a == compartment_b
            and compartment_a not in {"", "unresolved", "nan"}
        )
        if distinct:
            classification = "distinct_biological_processes_supported"
        elif same_family:
            classification = "same_process_family_different_root_view"
        elif not evidence_ok:
            classification = "process_distinctness_unresolved_program_evidence"
        else:
            classification = "process_distinctness_not_supported"
        rows.append(
            {
                "dataset": inputs.dataset,
                "root_a": root_a,
                "root_b": root_b,
                "root_a_cellular_compartment": compartment_a,
                "root_b_cellular_compartment": compartment_b,
                "root_a_biological_process": process_a,
                "root_b_biological_process": process_b,
                "n_programs_available": len(program_columns),
                "program_centroid_cosine_similarity": cosine,
                "program_centroid_distance": distance,
                "max_absolute_program_mean_difference": maximum,
                "top_differential_program": top_program,
                "both_roots_multi_gene_program_supported": evidence_ok,
                "distinct_process_supported": distinct,
                "process_relation_classification": classification,
                "process_threshold_provenance": "existing v7.4 truth-first thresholds: distance>=0.25 and max_difference>=0.50",
            }
        )
    return pd.DataFrame(rows)


def relation_arrays(
    inputs: DatasetInputs, progression: np.ndarray, root_a: int, root_b: int
) -> dict[str, np.ndarray]:
    left = inputs.a_raw[:, root_a]
    right = inputs.a_raw[:, root_b]
    difference = np.abs(left - right)
    depth_consistency = np.clip(
        1.0 - np.abs(progression[:, root_a] - progression[:, root_b]), 0.0, 1.0
    )
    shared = np.minimum(left, right) * (1.0 - difference)
    concordant = left * right * (1.0 - difference) * depth_consistency * 0.85
    discordant = (
        np.maximum(right * (1.0 - left), left * (1.0 - right))
        * difference
        * (1.0 - depth_consistency)
        * 0.40
    )
    return {
        "shared_state_overlap": shared,
        "depth_concordant_overlap": concordant,
        "depth_discordant_overlap": discordant,
    }


def connected_relation_regions(
    dataset: str,
    root_a: str,
    root_b: str,
    shared_edges: set[tuple[int, int]],
    shared_nodes: set[int],
    scores: dict[str, np.ndarray],
    event_threshold: float,
) -> pd.DataFrame:
    rows = []
    graph = nx.Graph()
    graph.add_nodes_from(shared_nodes)
    graph.add_edges_from(shared_edges)
    for relation, values in scores.items():
        selected = {
            node
            for node in shared_nodes
            if np.isfinite(values[node]) and values[node] >= event_threshold
        }
        induced = graph.subgraph(selected)
        components = sorted(
            nx.connected_components(induced),
            key=lambda nodes: (-len(nodes), min(nodes)),
        )
        for rank, component in enumerate(components, 1):
            node_ids = sorted(int(node) for node in component)
            subgraph = induced.subgraph(component)
            region_scores = values[node_ids]
            rows.append(
                {
                    "dataset": dataset,
                    "root_a": root_a,
                    "root_b": root_b,
                    "structural_relation": relation,
                    "region_rank": rank,
                    "n_nodes": len(node_ids),
                    "n_shared_tree_edges": subgraph.number_of_edges(),
                    "mean_score": float(np.mean(region_scores)),
                    "max_score": float(np.max(region_scores)),
                    "node_ids": "|".join(map(str, node_ids)),
                    "singleton_region": len(node_ids) < 2 or subgraph.number_of_edges() < 1,
                    "eligible_for_main_result": len(node_ids) >= 2
                    and subgraph.number_of_edges() >= 1,
                    "discovery_tree": "v7.4.6 relation-modifier-free BASE_ONLY component MST",
                }
            )
    return pd.DataFrame(rows)


def pair_and_region_audit(
    inputs: DatasetInputs,
    progression: np.ndarray,
    event_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    edge_sets = root_edge_sets(inputs.base_mst, inputs.roots)
    node_sets = root_node_sets(edge_sets, inputs.anchors, inputs.nodes)
    pair_rows = []
    region_frames = []
    for k_pos, l_pos in combinations(range(len(inputs.roots)), 2):
        root_a, root_b = inputs.roots[k_pos], inputs.roots[l_pos]
        nodes_a, nodes_b = node_sets[root_a], node_sets[root_b]
        edges_a, edges_b = edge_sets[root_a], edge_sets[root_b]
        shared_nodes = nodes_a & nodes_b
        shared_edges = edges_a & edges_b
        node_union = nodes_a | nodes_b
        edge_union = edges_a | edges_b
        arrays = relation_arrays(inputs, progression, k_pos, l_pos)
        regions = connected_relation_regions(
            inputs.dataset,
            root_a,
            root_b,
            shared_edges,
            shared_nodes,
            arrays,
            event_threshold,
        )
        if not regions.empty:
            region_frames.append(regions)
        main_counts = (
            regions.loc[regions["eligible_for_main_result"]]
            .groupby("structural_relation")
            .size()
            .to_dict()
            if not regions.empty
            else {}
        )
        structural_classes = [
            relation
            for relation in [
                "shared_state_overlap",
                "depth_concordant_overlap",
                "depth_discordant_overlap",
            ]
            if main_counts.get(relation, 0) > 0
        ]
        pair_rows.append(
            {
                "dataset": inputs.dataset,
                "root_a": root_a,
                "root_b": root_b,
                "support_node_overlap_min_fraction": len(shared_nodes)
                / max(min(len(nodes_a), len(nodes_b)), 1),
                "support_node_jaccard": len(shared_nodes) / max(len(node_union), 1),
                "formal_base_edge_jaccard": len(shared_edges) / max(len(edge_union), 1),
                "n_shared_nodes": len(shared_nodes),
                "n_shared_base_tree_edges": len(shared_edges),
                "n_main_shared_state_regions": main_counts.get("shared_state_overlap", 0),
                "n_main_depth_concordant_regions": main_counts.get(
                    "depth_concordant_overlap", 0
                ),
                "n_main_depth_discordant_regions": main_counts.get(
                    "depth_discordant_overlap", 0
                ),
                "structural_relation_classes": "|".join(structural_classes)
                if structural_classes
                else "insufficient_relation_evidence",
                "old_collision_label_allowed": False,
                "old_promotion_label_allowed": False,
                "old_inhibition_label_allowed": False,
                "mechanistic_promotion_supported": False,
                "mechanistic_inhibition_supported": False,
                "mechanism_classification": "insufficient_relation_evidence",
            }
        )
    regions = (
        pd.concat(region_frames, ignore_index=True, sort=False)
        if region_frames
        else pd.DataFrame()
    )
    return pd.DataFrame(pair_rows), regions


def write_report(
    output: Path,
    pairs: pd.DataFrame,
    regions: pd.DataFrame,
    topology: pd.DataFrame,
    config: dict[str, object],
    config_hash: str,
) -> None:
    main_regions = regions.loc[regions["eligible_for_main_result"]] if not regions.empty else regions
    changed = topology.loc[topology["relation_modifier_changed_topology"]]
    spatial_supported = pairs.loc[pairs["spatial_interface_supported"]]
    same_family = pairs.loc[
        pairs["process_relation_classification"]
        == "same_process_family_different_root_view"
    ]
    lines = [
        "# v7.4.8 Truth-First 跨树关系审计候选",
        "",
        "## 结论",
        "",
        "- 原 v7.4.7 的结构分数可以保留为结构证据，但 `collision / promotion / inhibition` 不能直接作为物理碰撞或生物学促进/抑制机制。",
        "- 关系发现已移回不含 relation modifier 的 v7.4.6 BASE_ONLY component MST，避免用修改后的树验证修改树的同一关系。",
        "- 旧标签已分别改为 `shared_state_overlap`、`depth_concordant_overlap`、`depth_discordant_overlap`。",
        "- 只有至少含 2 个节点且含共享树边的连通区域进入主结果；孤立热点仅保留在补充审计。",
        "- promotion-like / inhibition-like 必须另有定向分子响应证据；本轮没有把结构一致/不一致伪装成机制证据。",
        "",
        "## 数量审计",
        "",
        f"- root pairs: {len(pairs)}",
        f"- connected main structural regions: {len(main_regions)}",
        f"- spatially enriched interfaces after BH-FDR: {len(spatial_supported)}",
        f"- same-process-family root pairs: {len(same_family)}",
        f"- roots whose MST changed after relation modifiers: {len(changed)} / {len(topology)}",
        f"- total added edges: {int(topology['n_added_by_relation_modifiers'].sum())}",
        f"- total removed edges: {int(topology['n_removed_by_relation_modifiers'].sum())}",
        "",
        "## 正式解释边界",
        "",
        "- `significant_shared_state_overlap`：结构重叠同时具有真实空间富集支持；不是物理细胞碰撞。",
        "- `spatial_interface_supported`：两条 root membership 在真实坐标的 kNN 接触高于分层置换零分布。",
        "- `depth_concordant_overlap`：共享区域内 root-relative depth 一致；不等于一条轨迹促进另一条。",
        "- `depth_discordant_overlap`：共享区域内 root-relative depth 不一致；不等于分子抑制。",
        "- `same_process_family_different_root_view`：当前程序差异不足以证明两个独立生物过程。",
        "",
        "## 尚未满足的机制证据",
        "",
        "- 没有 pair-directed 的 `k→l` 与 `l→k` 非对称效应估计。",
        "- 没有在控制样本、切片、compartment 与 baseline 后验证 target program 的正/负响应。",
        "- 没有独立 ligand–receptor / downstream-response 证据。",
        "- 已有 100-run bootstrap 只保存 root/MST 稳定性摘要与哈希，不能重建本次关系区域的 bootstrap recurrence；因此未伪造 ≥0.7 的关系复现率。",
        "",
        "## 文件",
        "",
        "- `ALL7_TRUTH_FIRST_PAIR_AUDIT.csv`：每个 root pair 的完整证据等级。",
        "- `ALL7_CONNECTED_STRUCTURAL_REGIONS.csv`：连通区域与 singleton 补充记录。",
        "- `ALL7_SPATIAL_PERMUTATION_AUDIT.csv`：真实空间 kNN 置换、p 值与 BH q 值。",
        "- `ALL7_PROCESS_DISTINCTNESS_CURRENT_ROOTS.csv`：按当前 exact roots 重算的程序差异。",
        "- `ALL7_RELATION_MODIFIER_TOPOLOGY_DEPENDENCY.csv`：modifier-off 与 relation-aware 树差异。",
        "- `METHOD_SEMANTICS_CORRECTION.csv`：旧名到严格术语的映射。",
        "",
        f"Configuration hash: `{config_hash}`",
        "",
        "本目录是候选审计，不自动替换或重新冻结 v7.4.7。",
    ]
    (output / "FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path("."))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/v7_4_8_0_truth_first_cross_tree_relation_audit"),
    )
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--knn-k", type=int, default=15)
    parser.add_argument("--minimum-permutation-stratum", type=int, default=4)
    parser.add_argument("--event-threshold", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20260729)
    args = parser.parse_args()

    project = args.project.resolve()
    output = (project / args.output).resolve() if not args.output.is_absolute() else args.output
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "method_id": "v7.4.8.0_truth_first_cross_tree_relation_audit_candidate",
        "formal_tree_outputs_modified": False,
        "discovery_tree": "v7.4.6 relation-modifier-free BASE_ONLY component MST",
        "comparison_tree": "v7.4.7.0 relation-aware FINAL",
        "event_threshold": args.event_threshold,
        "event_threshold_provenance": "existing legacy event threshold; no result-dependent tuning",
        "knn_k": args.knn_k,
        "spatial_permutations": args.permutations,
        "minimum_permutation_stratum": args.minimum_permutation_stratum,
        "permutation_seed": args.seed,
        "dataset_seed_policy": "base seed + first 32 bits of SHA256(dataset), independent of execution order",
        "multiple_testing": "global Benjamini-Hochberg across all root pairs",
        "main_region_rule": "at least 2 nodes and at least 1 edge shared by both base trees",
        "process_distance_threshold": 0.25,
        "process_max_difference_threshold": 0.50,
        "process_threshold_provenance": "existing v7.4 truth-first definitions",
        "mechanism_label_policy": "never infer promotion/inhibition from structural overlap alone",
    }
    config_hash = canonical_json_hash(config)
    (output / "EFFECTIVE_AUDIT_CONFIG.json").write_text(
        json.dumps({**config, "configuration_hash": config_hash}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )

    start = time.time()
    pair_frames = []
    region_frames = []
    topology_frames = []
    spatial_frames = []
    process_frames = []
    spatial_provenance = []
    dataset_status = []
    for dataset in DATASETS:
        dataset_start = time.time()
        try:
            inputs = load_dataset(project, dataset)
            progression = graph_distances(inputs)
            topology = topology_audit(inputs)
            pairs, regions = pair_and_region_audit(
                inputs, progression, args.event_threshold
            )
            base_edges = root_edge_sets(inputs.base_mst, inputs.roots)
            base_nodes = root_node_sets(base_edges, inputs.anchors, inputs.nodes)
            process = load_current_process_profiles(project, inputs, base_nodes)
            spatial, provenance = spatial_permutation_audit(
                project,
                inputs,
                args.permutations,
                args.knn_k,
                args.minimum_permutation_stratum,
                args.seed
                + int(hashlib.sha256(dataset.encode("utf-8")).hexdigest()[:8], 16),
            )
            pair_frames.append(pairs)
            if not regions.empty:
                region_frames.append(regions)
            topology_frames.append(topology)
            spatial_frames.append(spatial)
            if not process.empty:
                process_frames.append(process)
            spatial_provenance.append(provenance)
            dataset_status.append(
                {
                    "dataset": dataset,
                    "status": "PASS",
                    "n_roots": len(inputs.roots),
                    "n_pairs": len(pairs),
                    "runtime_seconds": time.time() - dataset_start,
                    "error": "",
                }
            )
        except Exception as exc:
            dataset_status.append(
                {
                    "dataset": dataset,
                    "status": "FAIL",
                    "n_roots": math.nan,
                    "n_pairs": math.nan,
                    "runtime_seconds": time.time() - dataset_start,
                    "error": repr(exc),
                }
            )

    pairs = pd.concat(pair_frames, ignore_index=True, sort=False)
    regions = (
        pd.concat(region_frames, ignore_index=True, sort=False)
        if region_frames
        else pd.DataFrame()
    )
    topology = pd.concat(topology_frames, ignore_index=True, sort=False)
    spatial = pd.concat(spatial_frames, ignore_index=True, sort=False)
    process = (
        pd.concat(process_frames, ignore_index=True, sort=False)
        if process_frames
        else pd.DataFrame()
    )
    spatial["spatial_bh_q"] = bh_adjust(spatial["permutation_p_greater"])
    spatial["spatial_test_informative"] = (
        np.isfinite(spatial["null_sd"]) & (spatial["null_sd"] > EPS)
    )
    spatial["spatial_interface_supported"] = (
        spatial["spatial_test_informative"]
        &
        (spatial["spatial_bh_q"] <= 0.05)
        & (spatial["spatial_enrichment_ratio"] > 1.0)
    )
    pairs = pairs.merge(
        spatial[
            [
                "dataset",
                "root_a",
                "root_b",
                "observed_weighted_cross_tree_knn_contact",
                "spatial_enrichment_ratio",
                "permutation_p_greater",
                "spatial_bh_q",
                "spatial_test_informative",
                "spatial_interface_supported",
            ]
        ],
        on=["dataset", "root_a", "root_b"],
        how="left",
        validate="one_to_one",
    )
    if not process.empty:
        pairs = pairs.merge(
            process,
            on=["dataset", "root_a", "root_b"],
            how="left",
            validate="one_to_one",
        )
    else:
        pairs["process_relation_classification"] = (
            "process_distinctness_unresolved_program_evidence"
        )
    pairs["strict_primary_classification"] = np.where(
        pairs["process_relation_classification"]
        == "same_process_family_different_root_view",
        "same_process_family_different_root_view",
        np.where(
            pairs["spatial_interface_supported"].fillna(False)
            & (pairs["n_main_shared_state_regions"] > 0),
            "significant_shared_state_overlap",
            np.where(
                pairs["spatial_interface_supported"].fillna(False),
                "spatial_interface_supported",
                np.where(
                    pairs["n_main_shared_state_regions"] > 0,
                    "shared_state_overlap_structural_only",
                    "insufficient_relation_evidence",
                ),
            ),
        ),
    )
    pairs["relation_region_bootstrap_recurrence"] = np.nan
    pairs["relation_region_bootstrap_recurrence_available"] = False
    pairs["eligible_for_main_mechanism_claim"] = False
    pairs["eligible_for_main_structural_claim"] = (
        pairs["strict_primary_classification"] != "insufficient_relation_evidence"
    )

    pairs.to_csv(output / "ALL7_TRUTH_FIRST_PAIR_AUDIT.csv", index=False, encoding="utf-8-sig")
    regions.to_csv(
        output / "ALL7_CONNECTED_STRUCTURAL_REGIONS.csv",
        index=False,
        encoding="utf-8-sig",
    )
    topology.to_csv(
        output / "ALL7_RELATION_MODIFIER_TOPOLOGY_DEPENDENCY.csv",
        index=False,
        encoding="utf-8-sig",
    )
    spatial.to_csv(
        output / "ALL7_SPATIAL_PERMUTATION_AUDIT.csv",
        index=False,
        encoding="utf-8-sig",
    )
    process.to_csv(
        output / "ALL7_PROCESS_DISTINCTNESS_CURRENT_ROOTS.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(dataset_status).to_csv(
        output / "DATASET_STATUS.csv", index=False, encoding="utf-8-sig"
    )
    (output / "SPATIAL_NULL_PROVENANCE.json").write_text(
        json.dumps(spatial_provenance, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    semantics = pd.DataFrame(
        [
            {
                "legacy_label": "collision",
                "strict_structural_label": "shared_state_overlap",
                "allowed_claim": "shared membership / shared structural state",
                "forbidden_claim_without_independent_evidence": "physical cell collision",
            },
            {
                "legacy_label": "promotion",
                "strict_structural_label": "depth_concordant_overlap",
                "allowed_claim": "concordant root-relative depth in shared space",
                "forbidden_claim_without_independent_evidence": "one trajectory promotes another",
            },
            {
                "legacy_label": "inhibition",
                "strict_structural_label": "depth_discordant_overlap",
                "allowed_claim": "discordant root-relative depth / membership segregation",
                "forbidden_claim_without_independent_evidence": "molecular or cellular inhibition",
            },
        ]
    )
    semantics.to_csv(output / "METHOD_SEMANTICS_CORRECTION.csv", index=False, encoding="utf-8-sig")
    blockers = pd.DataFrame(
        [
            {
                "evidence_layer": "relation-region bootstrap recurrence",
                "status": "UNAVAILABLE_FROM_SAVED_RUNS",
                "reason": "100-run bootstrap files retain root-level hashes and summary metrics, not per-run A/U/tree tables needed to reconstruct pair-specific regions",
                "effect": "no relation region is promoted using a fabricated recurrence >=0.7",
            },
            {
                "evidence_layer": "directed promotion/inhibition response",
                "status": "NOT_ESTABLISHED",
                "reason": "current pair score is symmetric and no conditional k->l versus l->k target-response model is present",
                "effect": "promotion_like_supported and inhibition_like_supported remain false",
            },
            {
                "evidence_layer": "independent molecular mechanism",
                "status": "NOT_ESTABLISHED",
                "reason": "no independently validated ligand-receptor plus downstream-response test is linked to the current relation regions",
                "effect": "paper claims are restricted to structural overlap/interface semantics",
            },
        ]
    )
    blockers.to_csv(output / "BLOCKERS.csv", index=False, encoding="utf-8-sig")

    status_frame = pd.DataFrame(dataset_status)
    all_pass = bool((status_frame["status"] == "PASS").all())
    status = {
        "status": "PASS_ALL7_AUDIT_COMPLETE" if all_pass else "PARTIAL_RESUMABLE",
        "formal_outputs_modified": False,
        "candidate_not_frozen": True,
        "configuration_hash": config_hash,
        "datasets_passed": status_frame.loc[
            status_frame["status"] == "PASS", "dataset"
        ].tolist(),
        "datasets_failed": status_frame.loc[
            status_frame["status"] != "PASS", "dataset"
        ].tolist(),
        "runtime_seconds": time.time() - start,
        "mechanistic_promotion_claims": 0,
        "mechanistic_inhibition_claims": 0,
    }
    (output / "RUN_STATUS.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_report(output, pairs, regions, topology, config, config_hash)
    validation_checks = {
        "twenty_unique_root_pairs": bool(
            len(pairs) == 20
            and not pairs.duplicated(["dataset", "root_a", "root_b"]).any()
        ),
        "all_seven_datasets_present": bool(pairs["dataset"].nunique() == 7),
        "no_structural_score_promoted_to_mechanistic_promotion": bool(
            not pairs["mechanistic_promotion_supported"].any()
        ),
        "no_structural_score_promoted_to_mechanistic_inhibition": bool(
            not pairs["mechanistic_inhibition_supported"].any()
        ),
        "spatial_q_values_valid": bool(spatial["spatial_bh_q"].between(0, 1).all()),
        "spatial_coordinate_coverage_complete": bool(
            (spatial["coordinate_coverage"] == 1.0).all()
        ),
        "formal_outputs_declared_read_only": True,
    }
    validation_checks["status"] = (
        "PASS" if all(validation_checks.values()) else "FAIL"
    )
    (output / "VALIDATION_CHECKS.json").write_text(
        json.dumps(validation_checks, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest_rows = []
    for path in sorted(output.glob("*")):
        if path.is_file() and path.name != "OUTPUT_MANIFEST.csv":
            manifest_rows.append(
                {
                    "relative_path": path.relative_to(output).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": file_sha256(path),
                }
            )
    pd.DataFrame(manifest_rows).to_csv(
        output / "OUTPUT_MANIFEST.csv", index=False, encoding="utf-8-sig"
    )
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
