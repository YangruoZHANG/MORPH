#!/usr/bin/env python
"""Freeze-preparation audit for the v7.8.0 coupled trajectory system.

This runner does not alter A0 nodes, roots, memberships, pseudotime, internal
edges, relation thresholds, relation weights, or selected relation edges.  It
only makes the already-selected branch-response priors operational in a
separate, explicitly model-based transition/fate allocation layer.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import shutil
import sys
import time
from pathlib import Path

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse


DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]
CORE_OUTPUTS = [
    "SUPPORTED_RELATION_EDGES_WITH_PROVENANCE.csv",
    "DOMINANT_LATENT_EXPLORATORY_RELATIONS.csv",
    "BRANCH_PRIOR_EFFECTIVENESS_AUDIT.csv",
    "BRANCH_TRANSITION_WEIGHT_AUDIT.csv",
    "TERMINAL_FATE_PROBABILITY_AUDIT.csv",
    "A0_VS_RELATION_AWARE_SYSTEM_COMPARISON.csv",
    "FINAL_COUPLED_GRAPH_EDGES.csv",
    "OPERATIONAL_AUDIT_DECISION.json",
]


def canonical_hash(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def edge_hash(frame: pd.DataFrame) -> str:
    rows = sorted(
        (
            str(row.dataset),
            str(row.root_id),
            min(int(row.source), int(row.target)),
            max(int(row.source), int(row.target)),
        )
        for row in frame.itertuples(index=False)
    )
    return canonical_hash(rows)


def load_programs(project: Path) -> dict[str, tuple[str, ...]]:
    path = project / "algorithm" / "analysis" / "infer_true_biological_cross_tree_relations_v749.py"
    spec = importlib.util.spec_from_file_location("v749_program_source", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.PROGRAMS


def parse_node(value: object) -> int:
    text = str(value)
    digits = "".join(character for character in text if character.isdigit())
    if not digits:
        raise ValueError(f"Cannot parse graph node from {value!r}")
    return int(digits)


def exact_node_program_scores(
    project: Path,
    dataset: str,
    program: str,
    genes: tuple[str, ...],
) -> tuple[pd.Series, dict]:
    map_path = (
        project
        / "NicheForest_v7_4_6_all7_reproduction_bundle"
        / "data"
        / dataset
        / "cell_to_metacell.csv"
    )
    raw_path = project / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cells.h5ad"
    mapping = pd.read_csv(
        map_path,
        usecols=["cell_index", "cell_name", "metacell_index", "metacell_id"],
    ).sort_values("cell_index", kind="stable")
    a = ad.read_h5ad(raw_path)
    try:
        indices = mapping["cell_index"].to_numpy(int)
        exact_universe = (
            len(mapping) == a.n_obs
            and mapping["cell_index"].nunique() == a.n_obs
            and indices.min(initial=0) == 0
            and indices.max(initial=-1) == a.n_obs - 1
            and np.array_equal(
                a.obs_names.astype(str).to_numpy()[indices],
                mapping["cell_name"].astype(str).to_numpy(),
            )
        )
        if not exact_universe:
            raise RuntimeError(f"{dataset}: formal cell-ID universe is not exactly aligned")

        gene_lookup = {str(name).upper(): position for position, name in enumerate(a.var_names)}
        measured = [gene for gene in genes if gene.upper() in gene_lookup]
        if len(measured) < 3:
            raise RuntimeError(
                f"{dataset}/{program}: only {len(measured)} measured signature genes; expected >=3"
            )
        columns = [gene_lookup[gene.upper()] for gene in measured]
        matrix = a[:, columns].X
        matrix = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
        matrix = np.asarray(matrix, dtype=float)
        if "total_counts" in a.obs:
            totals = pd.to_numeric(a.obs["total_counts"], errors="coerce").fillna(0).to_numpy(float)
        elif "transcript_counts" in a.obs:
            totals = pd.to_numeric(a.obs["transcript_counts"], errors="coerce").fillna(0).to_numpy(float)
        else:
            all_matrix = a.X
            totals = (
                np.asarray(all_matrix.sum(axis=1)).ravel()
                if sparse.issparse(all_matrix)
                else np.asarray(all_matrix).sum(axis=1)
            )
        normalized = np.log1p(matrix / np.maximum(totals[:, None], 1.0) * 1e4)
        cell_score = normalized.mean(axis=1)
        node = mapping["metacell_index"].to_numpy(int)
        n_nodes = int(node.max()) + 1
        counts = np.bincount(node, minlength=n_nodes)
        sums = np.bincount(node, weights=cell_score[indices], minlength=n_nodes)
        node_score = sums / np.maximum(counts, 1)
        if np.any(counts == 0):
            raise RuntimeError(f"{dataset}: formal graph contains nodes without exact cell membership")
        audit = {
            "dataset": dataset,
            "program": program,
            "raw_cells": int(a.n_obs),
            "mapped_cells": int(len(mapping)),
            "graph_nodes": int(n_nodes),
            "cell_ID_universe_exact": bool(exact_universe),
            "n_signature_genes": int(len(genes)),
            "n_measured_genes": int(len(measured)),
            "measured_genes": "|".join(measured),
            "mapping_sha256": file_hash(map_path),
            "raw_h5ad_sha256": file_hash(raw_path),
        }
        return pd.Series(node_score, index=np.arange(n_nodes), name="program_score"), audit
    finally:
        if getattr(a, "file", None) is not None:
            a.file.close()


def receiver_anchors(project: Path, dataset: str, receiver_root: str) -> pd.DataFrame:
    path = (
        project
        / "NicheForest_v7_4_6_all7_reproduction_bundle"
        / "reproduced_results_test"
        / dataset
        / "ROOT_ANCHOR_SETS.csv"
    )
    anchors = pd.read_csv(path)
    anchors = anchors.loc[anchors["root_cluster"].astype(str).eq(str(receiver_root))].copy()
    anchors["node_id"] = anchors["anchor_metacell"].map(parse_node)
    anchors["cluster_mass_weight"] = pd.to_numeric(
        anchors["cluster_mass_weight"], errors="coerce"
    ).fillna(0.0)
    anchors = anchors.groupby("node_id", as_index=False)["cluster_mass_weight"].sum()
    if anchors.empty or anchors["cluster_mass_weight"].sum() <= 0:
        raise RuntimeError(f"{dataset}/{receiver_root}: no positive exact anchor mass")
    anchors["source_mass"] = anchors["cluster_mass_weight"] / anchors["cluster_mass_weight"].sum()
    return anchors


def receiver_node_universe(project: Path, dataset: str, receiver_root: str) -> set[int]:
    path = (
        project
        / "NicheForest_v7_4_6_all7_reproduction_bundle"
        / "reproduced_results_test"
        / dataset
        / "COMPONENT_DETAIL.csv"
    )
    detail = pd.read_csv(path)
    detail = detail.loc[detail["root_cluster"].astype(str).eq(str(receiver_root))]
    nodes: set[int] = set()
    for value in detail["node_ids"].astype(str):
        nodes.update(int(item) for item in value.split("|") if item)
    if not nodes:
        raise RuntimeError(f"{dataset}/{receiver_root}: empty formal component node universe")
    return nodes


def directed_branch_model(
    edges: pd.DataFrame,
    anchors: pd.DataFrame,
    receiver_node_ids: set[int],
    node_program_score: pd.Series,
    prior: float,
    relation_type: str,
    tolerance: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    graph = nx.Graph()
    graph.add_nodes_from(sorted(receiver_node_ids))
    for row in edges.itertuples(index=False):
        graph.add_edge(
            int(row.source),
            int(row.target),
            cost=float(row.base_edge_cost),
            recurrence=max(float(row.edge_generation_recurrence), tolerance),
        )
    edge_nodes = set(graph.nodes)
    anchor_mass = {
        int(row.node_id): float(row.source_mass)
        for row in anchors.itertuples(index=False)
        if int(row.node_id) in edge_nodes
    }
    missing_anchor_mass = float(
        anchors.loc[~anchors["node_id"].isin(edge_nodes), "source_mass"].sum()
    )
    if not anchor_mass:
        raise RuntimeError("No exact receiver anchor is represented in the A0 edge universe")
    represented = sum(anchor_mass.values())
    anchor_mass = {node: mass / represented for node, mass in anchor_mass.items()}

    receiver_nodes = np.asarray(sorted(edge_nodes), dtype=int)
    raw_score = node_program_score.reindex(receiver_nodes)
    if raw_score.isna().any():
        raise RuntimeError("Receiver A0 node missing exact program score")
    mean = float(raw_score.mean())
    sd = float(raw_score.std(ddof=0))
    if not math.isfinite(sd) or sd <= tolerance:
        raise RuntimeError("Receiver program score has no usable variation")
    zscore = (raw_score - mean) / sd
    zmap = dict(zip(receiver_nodes, zscore.to_numpy(float)))

    distance: dict[int, float] = {}
    component_has_anchor: dict[int, bool] = {}
    for component_id, nodes in enumerate(nx.connected_components(graph)):
        sub = graph.subgraph(nodes)
        sources = sorted(set(nodes) & set(anchor_mass))
        component_has_anchor[component_id] = bool(sources)
        if not sources:
            continue
        local_distance = nx.multi_source_dijkstra_path_length(sub, sources, weight="cost")
        distance.update({int(node): float(value) for node, value in local_distance.items()})

    oriented = []
    unresolved_equal = 0
    no_anchor_edges = 0
    sign = -1.0 if relation_type == "inhibition_like" else 1.0
    for left, right, data in graph.edges(data=True):
        if left not in distance or right not in distance:
            no_anchor_edges += 1
            continue
        dl, dr = distance[left], distance[right]
        if abs(dl - dr) <= tolerance:
            unresolved_equal += 1
            continue
        source, target = (left, right) if dl < dr else (right, left)
        delta = float(zmap[target] - zmap[source])
        log_before_weight = float(math.log(data["recurrence"]) - float(data["cost"]))
        log_after_weight = float(log_before_weight + sign * prior * delta)
        oriented.append(
            {
                "source": int(source),
                "target": int(target),
                "distance_source": float(distance[source]),
                "distance_target": float(distance[target]),
                "program_z_source": float(zmap[source]),
                "program_z_target": float(zmap[target]),
                "program_z_delta": delta,
                "base_edge_cost": float(data["cost"]),
                "edge_generation_recurrence": float(data["recurrence"]),
                "log_transition_weight_before": log_before_weight,
                "log_transition_weight_after": log_after_weight,
            }
        )
    transition = pd.DataFrame(oriented)
    if transition.empty:
        raise RuntimeError("No exact-anchor-oriented receiver edges")

    transition["transition_weight_before"] = 1.0
    transition["transition_weight_after"] = 1.0
    transition["transition_probability_before"] = 1.0
    transition["transition_probability_after"] = 1.0
    for _, indices in transition.groupby("source", sort=False).groups.items():
        ids = list(indices)
        log_before = transition.loc[ids, "log_transition_weight_before"].to_numpy(float)
        log_after = transition.loc[ids, "log_transition_weight_after"].to_numpy(float)
        before = np.exp(log_before - np.max(log_before))
        after = np.exp(log_after - np.max(log_after))
        transition.loc[ids, "transition_weight_before"] = before
        transition.loc[ids, "transition_weight_after"] = after
        transition.loc[ids, "transition_probability_before"] = before / before.sum()
        transition.loc[ids, "transition_probability_after"] = after / after.sum()
    transition["transition_probability_change"] = (
        transition["transition_probability_after"]
        - transition["transition_probability_before"]
    )
    transition["is_branchpoint_edge"] = transition.groupby("source")["source"].transform("size") > 1

    directed = nx.DiGraph()
    directed.add_nodes_from(distance)
    directed.add_edges_from(
        (int(row.source), int(row.target)) for row in transition.itertuples(index=False)
    )
    ordered_nodes = sorted(distance, key=lambda node: (distance[node], node))
    mass_before = {node: float(anchor_mass.get(node, 0.0)) for node in distance}
    mass_after = dict(mass_before)
    before_lookup = {
        (int(row.source), int(row.target)): float(row.transition_probability_before)
        for row in transition.itertuples(index=False)
    }
    after_lookup = {
        (int(row.source), int(row.target)): float(row.transition_probability_after)
        for row in transition.itertuples(index=False)
    }
    for node in ordered_nodes:
        for child in directed.successors(node):
            mass_before[child] = mass_before.get(child, 0.0) + mass_before[node] * before_lookup[(node, child)]
            mass_after[child] = mass_after.get(child, 0.0) + mass_after[node] * after_lookup[(node, child)]
    terminals = sorted(node for node in distance if directed.out_degree(node) == 0)
    fate = pd.DataFrame(
        {
            "terminal_node": terminals,
            "fate_probability_before": [mass_before[node] for node in terminals],
            "fate_probability_after": [mass_after[node] for node in terminals],
        }
    )
    fate["absolute_change"] = (
        fate["fate_probability_after"] - fate["fate_probability_before"]
    )
    before_sum = float(fate["fate_probability_before"].sum())
    after_sum = float(fate["fate_probability_after"].sum())
    branch_edges = transition.loc[transition["is_branchpoint_edge"]].copy()
    if branch_edges.empty:
        raise RuntimeError("Receiver exact-anchor model has no branchpoint transitions")
    transition["downstream_fate_probability_before"] = np.nan
    transition["downstream_fate_probability_after"] = np.nan
    transition["downstream_fate_probability_change"] = np.nan
    for index, row in branch_edges.iterrows():
        branch_nodes = {int(row.target)} | nx.descendants(directed, int(row.target))
        branch_terminals = set(terminals) & branch_nodes
        branch_before = float(
            fate.loc[
                fate["terminal_node"].isin(branch_terminals), "fate_probability_before"
            ].sum()
        )
        branch_after = float(
            fate.loc[
                fate["terminal_node"].isin(branch_terminals), "fate_probability_after"
            ].sum()
        )
        transition.loc[index, "downstream_fate_probability_before"] = branch_before
        transition.loc[index, "downstream_fate_probability_after"] = branch_after
        transition.loc[index, "downstream_fate_probability_change"] = branch_after - branch_before
    branch_edges = transition.loc[transition["is_branchpoint_edge"]].copy()
    affected = branch_edges.sort_values(
        [
            "downstream_fate_probability_change",
            "transition_probability_change",
            "source",
            "target",
        ],
        ascending=[False, False, True, True],
        kind="stable",
    ).iloc[0]
    affected_nodes = {int(affected.target)} | nx.descendants(directed, int(affected.target))
    affected_terminals = sorted(set(terminals) & affected_nodes)
    affected_before = float(affected.downstream_fate_probability_before)
    affected_after = float(affected.downstream_fate_probability_after)
    summary = {
        "represented_exact_anchor_mass_before_renormalization": float(represented),
        "missing_anchor_mass": missing_anchor_mass,
        "n_receiver_nodes": int(len(receiver_nodes)),
        "n_receiver_A0_edges": int(len(edges)),
        "n_oriented_transition_edges": int(len(transition)),
        "n_equal_distance_unresolved_edges": int(unresolved_equal),
        "n_edges_in_components_without_exact_anchor": int(no_anchor_edges),
        "n_branchpoint_edges": int(branch_edges.shape[0]),
        "n_terminal_nodes": int(len(terminals)),
        "program_score_mean": mean,
        "program_score_sd": sd,
        "affected_branch": f"{int(affected.source)}->{int(affected.target)}",
        "affected_branch_source": int(affected.source),
        "affected_branch_target": int(affected.target),
        "affected_branch_distance_source": float(affected.distance_source),
        "affected_branch_distance_target": float(affected.distance_target),
        "affected_metacells": "|".join(map(str, sorted(affected_nodes))),
        "n_affected_metacells": int(len(affected_nodes)),
        "branch_score_before": float(affected.log_transition_weight_before),
        "branch_score_after": float(affected.log_transition_weight_after),
        "transition_weight_before": float(affected.transition_weight_before),
        "transition_weight_after": float(affected.transition_weight_after),
        "transition_probability_before": float(affected.transition_probability_before),
        "transition_probability_after": float(affected.transition_probability_after),
        "downstream_fate_probability_before": affected_before,
        "downstream_fate_probability_after": affected_after,
        "fate_probability_sum_before": before_sum,
        "fate_probability_sum_after": after_sum,
        "terminal_fate_L1_change": float(fate["absolute_change"].abs().sum()),
    }
    return transition, fate, summary


def one_run(project: Path, output: Path, config: dict, config_hash: str) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    v780 = project / "outputs" / "v7_8_0_latent_relation_guided_coupled_reconstruction"
    supported = pd.read_csv(v780 / "ALL7_FINAL_TYPED_RELATION_EDGES.csv")
    latent = pd.read_csv(v780 / "ALL7_DOMINANT_INFERRED_RELATIONS.csv")
    a0 = pd.read_csv(v780 / "BASELINE_A0_TRAJECTORY_EDGES.csv")
    relation_final = pd.read_csv(v780 / "RELATION_AWARE_FINAL_TRAJECTORY_EDGES.csv")
    v761_function = pd.read_csv(
        project
        / "outputs"
        / "v7_6_1_signed_spatial_functional_relation_reconstruction"
        / "ALL7_SIGNED_FUNCTIONAL_RELATIONS.csv"
    )
    programs = load_programs(project)
    tolerance = float(config["numerical_audit"]["tolerance"])
    probability_tolerance = float(config["numerical_audit"]["probability_sum_tolerance"])

    a0_hash = edge_hash(a0)
    relation_internal_hash = edge_hash(relation_final)
    if a0_hash != relation_internal_hash:
        raise RuntimeError("v7.8.0 relation-aware internal edge set differs from A0")

    prior_rows = []
    transition_frames = []
    fate_frames = []
    input_rows = []
    provenance_rows = []
    all_operational = True
    mapping_cache: dict[str, pd.DataFrame] = {}
    for relation_index, relation in supported.reset_index(drop=True).iterrows():
        dataset = str(relation.dataset)
        source_root = str(relation.root_A)
        receiver_root = str(relation.root_B)
        program = str(relation.program)
        relation_type = str(relation.relation_type)
        relation_id = f"{dataset}:{source_root}->{receiver_root}:{relation_type}:{program}"
        node_score, input_audit = exact_node_program_scores(
            project, dataset, program, tuple(programs[program])
        )
        input_rows.append(input_audit)
        receiver_edges = a0.loc[
            a0["dataset"].astype(str).eq(dataset)
            & a0["root_id"].astype(str).eq(receiver_root)
        ].copy()
        anchors = receiver_anchors(project, dataset, receiver_root)
        receiver_nodes = receiver_node_universe(project, dataset, receiver_root)
        transition, fate, summary = directed_branch_model(
            receiver_edges,
            anchors,
            receiver_nodes,
            node_score,
            float(relation.weighted_score),
            relation_type,
            tolerance,
        )
        map_path = (
            project
            / "NicheForest_v7_4_6_all7_reproduction_bundle"
            / "data"
            / dataset
            / "cell_to_metacell.csv"
        )
        if dataset not in mapping_cache:
            mapping_cache[dataset] = pd.read_csv(
                map_path, usecols=["metacell_index", "cell_index"]
            )
        affected_set = {
            int(value)
            for value in str(summary["affected_metacells"]).split("|")
            if value
        }
        affected_cells = int(
            mapping_cache[dataset]["metacell_index"].isin(affected_set).sum()
        )
        branch_score_change = summary["branch_score_after"] - summary["branch_score_before"]
        transition_change = (
            summary["transition_probability_after"]
            - summary["transition_probability_before"]
        )
        fate_change = (
            summary["downstream_fate_probability_after"]
            - summary["downstream_fate_probability_before"]
        )
        operational = (
            abs(branch_score_change) > tolerance
            and abs(transition_change) > tolerance
            and summary["terminal_fate_L1_change"] > tolerance
            and abs(summary["fate_probability_sum_before"] - 1.0) <= probability_tolerance
            and abs(summary["fate_probability_sum_after"] - 1.0) <= probability_tolerance
        )
        all_operational &= operational
        prior_rows.append(
            {
                "relation_id": relation_id,
                "dataset": dataset,
                "relation_type": relation_type,
                "source_root": source_root,
                "receiver_root": receiver_root,
                "receiver_program": program,
                "confidence_level": relation.confidence_level,
                "weighted_relation_score": float(relation.weighted_score),
                "branch_prior_A0": 0.0,
                "branch_prior_relation_aware": float(relation.weighted_score),
                "branch_prior_absolute_change": float(relation.weighted_score),
                "branch_prior_relative_change": "undefined_from_zero_baseline",
                **summary,
                "branch_score_absolute_change": branch_score_change,
                "transition_probability_absolute_change": transition_change,
                "downstream_fate_probability_absolute_change": fate_change,
                "n_affected_cells": affected_cells,
                "prior_operational": operational,
                "numerical_claim_scope": "model_based_transition_and_fate_allocation_not_observed_time",
            }
        )
        transition.insert(0, "relation_id", relation_id)
        transition.insert(1, "dataset", dataset)
        transition.insert(2, "source_root", source_root)
        transition.insert(3, "receiver_root", receiver_root)
        transition.insert(4, "receiver_program", program)
        transition_frames.append(transition)
        fate.insert(0, "relation_id", relation_id)
        fate.insert(1, "dataset", dataset)
        fate.insert(2, "receiver_root", receiver_root)
        fate.insert(3, "receiver_program", program)
        fate_frames.append(fate)

        evidence = v761_function.loc[
            v761_function["dataset"].astype(str).eq(dataset)
            & v761_function["source_root"].astype(str).eq(source_root)
            & v761_function["receiver_root"].astype(str).eq(receiver_root)
            & v761_function["receiver_target_program"].astype(str).eq(program)
        ]
        if len(evidence) != 1:
            raise RuntimeError(f"{relation_id}: expected one v7.6.1 evidence row, found {len(evidence)}")
        evidence = evidence.iloc[0]
        provenance_rows.append(
            {
                "relation_id": relation_id,
                "dataset": dataset,
                "relation_type": relation_type,
                "source_root": source_root,
                "receiver_root": receiver_root,
                "receiver_program": program,
                "relation_evidence": evidence.functional_relation_status,
                "confidence_level": relation.confidence_level,
                "evaluation_design": evidence.evaluation_design,
                "source_branch": "not_localized_by_v7.6.1_spatial_block_OOF",
                "source_depth": "not_identifiable_from_cross_sectional_OOF",
                "receiver_branch": summary["affected_branch"],
                "receiver_depth_start": summary["affected_branch_distance_source"],
                "receiver_depth_end": summary["affected_branch_distance_target"],
                "receiver_depth_definition": "exact_anchor_weighted_graph_distance",
                "best_source_ligand": evidence.best_source_ligand,
                "best_target_receptor": evidence.best_target_receptor,
                "OOF_effect_beta": float(evidence.best_lr_beta),
                "bootstrap_sign_recurrence": float(evidence.best_lr_bootstrap_sign_recurrence),
                "weighted_score": float(relation.weighted_score),
                "affected_branch": summary["affected_branch"],
                "affected_metacells": summary["n_affected_metacells"],
                "affected_cells": affected_cells,
                "final_action": "apply_operational_receiver_branch_response_prior",
                "causal_claim_allowed": False,
            }
        )

    prior_audit = pd.DataFrame(prior_rows)
    transition_audit = pd.concat(transition_frames, ignore_index=True)
    fate_audit = pd.concat(fate_frames, ignore_index=True)
    provenance = pd.DataFrame(provenance_rows)
    input_audit = pd.DataFrame(input_rows)

    latent_output = latent.copy()
    latent_output["output_layer"] = "dominant_latent_exploratory"
    latent_output["counted_as_supported"] = False
    latent_output["claim_scope"] = (
        "highest_scoring_inferred_relation_under_locked_model_not_statistically_or_biologically_validated"
    )

    internal_layer = relation_final.copy()
    internal_layer["edge_layer"] = "A0_internal_trajectory"
    internal_layer["relation_type"] = ""
    internal_layer["source_root"] = internal_layer["root_id"]
    internal_layer["receiver_root"] = internal_layer["root_id"]
    internal_layer["receiver_program"] = ""
    internal_layer["weighted_relation_score"] = np.nan
    relation_layer = supported.copy()
    relation_layer["edge_layer"] = "supported_typed_cross_tree_relation"
    relation_layer["root_id"] = ""
    relation_layer["candidate_tree_id"] = ""
    relation_layer["source"] = relation_layer["root_A"]
    relation_layer["target"] = relation_layer["root_B"]
    relation_layer["base_edge_cost"] = np.nan
    relation_layer["edge_generation_recurrence"] = np.nan
    relation_layer["selected_by_v780"] = True
    relation_layer["source_root"] = relation_layer["root_A"]
    relation_layer["receiver_root"] = relation_layer["root_B"]
    relation_layer["receiver_program"] = relation_layer["program"]
    relation_layer["weighted_relation_score"] = relation_layer["weighted_score"]
    coupled_columns = [
        "dataset",
        "edge_layer",
        "root_id",
        "candidate_tree_id",
        "source",
        "target",
        "base_edge_cost",
        "edge_generation_recurrence",
        "selected_by_v780",
        "relation_type",
        "source_root",
        "receiver_root",
        "receiver_program",
        "weighted_relation_score",
    ]
    coupled = pd.concat(
        [internal_layer[coupled_columns], relation_layer[coupled_columns]],
        ignore_index=True,
    )

    comparison_rows = []
    for dataset in DATASETS:
        local_a0 = a0.loc[a0["dataset"].astype(str).eq(dataset)]
        local_relation = supported.loc[supported["dataset"].astype(str).eq(dataset)]
        local_prior = prior_audit.loc[prior_audit["dataset"].astype(str).eq(dataset)]
        comparison_rows.append(
            {
                "dataset": dataset,
                "A0_internal_trajectory_edges": int(len(local_a0)),
                "relation_aware_internal_trajectory_edges": int(
                    len(relation_final.loc[relation_final["dataset"].astype(str).eq(dataset)])
                ),
                "internal_edges_added": 0,
                "internal_edges_removed": 0,
                "internal_topology_changed": False,
                "supported_typed_relation_edges_added": int(len(local_relation)),
                "branch_priors_changed": int(len(local_prior)),
                "affected_branches": "|".join(local_prior["affected_branch"].astype(str)),
                "affected_metacells": int(local_prior["n_affected_metacells"].sum()) if len(local_prior) else 0,
                "affected_cells": int(local_prior["n_affected_cells"].sum()) if len(local_prior) else 0,
                "transition_probability_L1_selected_branch_change": float(
                    local_prior["transition_probability_absolute_change"].abs().sum()
                )
                if len(local_prior)
                else 0.0,
                "terminal_fate_probability_L1_change": float(
                    local_prior["terminal_fate_L1_change"].sum()
                )
                if len(local_prior)
                else 0.0,
                "dominant_latent_relation_reported": bool(
                    len(latent_output.loc[latent_output["dataset"].astype(str).eq(dataset)])
                ),
            }
        )
    comparison = pd.DataFrame(comparison_rows)

    topology_unchanged = a0_hash == relation_internal_hash
    exact_inputs = bool(input_audit["cell_ID_universe_exact"].all())
    supported_count_ok = len(supported) == 2
    operational_pass = bool(
        all_operational and topology_unchanged and exact_inputs and supported_count_ok
    )
    decision = {
        "operational_audit_status": (
            "V780_BRANCH_PRIOR_OPERATIONAL_PASS"
            if operational_pass
            else "V780_BRANCH_PRIOR_NOT_OPERATIONAL"
        ),
        "config_sha256": config_hash,
        "baseline_internal_topology": "A0",
        "A0_internal_edge_sha256": a0_hash,
        "relation_aware_internal_edge_sha256": relation_internal_hash,
        "relation_aware_internal_topology_changes": 0,
        "supported_typed_relation_edges": int(len(supported)),
        "supported_promotion_like_edges": int(
            supported["relation_type"].astype(str).eq("promotion_like").sum()
        ),
        "supported_collision_like_edges": int(
            supported["relation_type"].astype(str).eq("collision_like").sum()
        ),
        "supported_inhibition_like_edges": int(
            supported["relation_type"].astype(str).eq("inhibition_like").sum()
        ),
        "latent_dominant_relations": int(latent_output["dataset"].nunique()),
        "branch_response_priors_applied": [
            f"{row.dataset} {row.receiver_program}"
            for row in prior_audit.itertuples(index=False)
            if bool(row.prior_operational)
        ],
        "all_formal_cell_ID_universes_exact": exact_inputs,
        "all_prior_effects_numerically_operational": bool(all_operational),
        "causal_claims": False,
        "final_object": "relation-aware coupled trajectory graph",
    }

    provenance.to_csv(output / "SUPPORTED_RELATION_EDGES_WITH_PROVENANCE.csv", index=False)
    latent_output.to_csv(output / "DOMINANT_LATENT_EXPLORATORY_RELATIONS.csv", index=False)
    prior_audit.to_csv(output / "BRANCH_PRIOR_EFFECTIVENESS_AUDIT.csv", index=False)
    transition_audit.to_csv(output / "BRANCH_TRANSITION_WEIGHT_AUDIT.csv", index=False)
    fate_audit.to_csv(output / "TERMINAL_FATE_PROBABILITY_AUDIT.csv", index=False)
    comparison.to_csv(output / "A0_VS_RELATION_AWARE_SYSTEM_COMPARISON.csv", index=False)
    coupled.to_csv(output / "FINAL_COUPLED_GRAPH_EDGES.csv", index=False)
    input_audit.to_csv(output / "FORMAL_INPUT_UNIVERSE_AND_PROGRAM_AUDIT.csv", index=False)
    (output / "OPERATIONAL_AUDIT_DECISION.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return decision


def write_final_report(output: Path, decision: dict, comparison: pd.DataFrame) -> None:
    prior = pd.read_csv(output / "BRANCH_PRIOR_EFFECTIVENESS_AUDIT.csv")
    program = pd.read_csv(output / "FORMAL_INPUT_UNIVERSE_AND_PROGRAM_AUDIT.csv")
    latent = pd.read_csv(output / "DOMINANT_LATENT_EXPLORATORY_RELATIONS.csv")
    clean = pd.read_csv(output / "CLEAN_RERUN_HASH_COMPARISON.csv")
    rows = [
        "# v7.8.0 freeze-preparation operational audit",
        "",
        f"- Final status: `{decision['final_status']}`",
        f"- Operational status: `{decision['operational_audit_status']}`",
        f"- Configuration SHA-256: `{decision['config_sha256']}`",
        "- Internal trajectory topology: exact A0 edge set, unchanged.",
        "- Transition and fate values are model allocations on the fixed topology; they are not observed experimental time or causal effects.",
        "- Supported and latent exploratory relation layers remain strictly separate.",
        "- No relation threshold, confidence weight, candidate tree, selected root, or A0 edge was changed.",
        "",
        "## Final object",
        "",
        "`A0 internal trajectories + supported typed cross-tree relation edges + operational branch-response priors`",
        "",
        "## Operational prior results",
        "",
        prior[
            [
                "dataset",
                "source_root",
                "receiver_root",
                "receiver_program",
                "weighted_relation_score",
                "affected_branch",
                "n_affected_metacells",
                "n_affected_cells",
                "transition_probability_before",
                "transition_probability_after",
                "downstream_fate_probability_before",
                "downstream_fate_probability_after",
                "terminal_fate_L1_change",
                "prior_operational",
            ]
        ].to_markdown(index=False),
        "",
        "The operational update uses exact-anchor multi-source graph distance on the unchanged A0 forest. "
        "At each directed branch, the existing recurrence/cost weight is multiplied by "
        "`exp(+prior × Δprogram_z)` for promotion-like relations and normalized only among "
        "that node's outgoing branches. Terminal fate allocations are then propagated from "
        "the exact anchor mass. Equal-distance edges remain in A0 but are not assigned a "
        "direction in this model layer.",
        "",
        "## Formal input and program coverage",
        "",
        program[
            [
                "dataset",
                "program",
                "raw_cells",
                "mapped_cells",
                "graph_nodes",
                "cell_ID_universe_exact",
                "n_signature_genes",
                "n_measured_genes",
                "measured_genes",
            ]
        ].to_markdown(index=False),
        "",
        "The program effects are therefore panel-measured program scores, not full-transcriptome "
        "signature estimates. This limitation does not invalidate numerical operation, but it "
        "limits biological breadth and forbids causal interpretation.",
        "",
        "## All-seven comparison",
        "",
        comparison.to_markdown(index=False),
        "",
        "## Supported versus latent relation layers",
        "",
        f"- Supported final typed relations: {decision['supported_typed_relation_edges']} "
        f"(promotion-like {decision['supported_promotion_like_edges']}, "
        f"collision-like {decision['supported_collision_like_edges']}, "
        f"inhibition-like {decision['supported_inhibition_like_edges']}).",
        f"- Dominant latent exploratory relations: {decision['latent_dominant_relations']} datasets.",
        "",
        latent[
            [
                "dataset",
                "relation_type",
                "root_A",
                "root_B",
                "program",
                "weighted_score",
                "confidence_level",
                "dominant_is_none",
                "counted_as_supported",
            ]
        ].to_markdown(index=False),
        "",
        "## Reproducibility",
        "",
        clean[["core_output", "hash_identical"]].to_markdown(index=False),
        "",
        "All core hashes were identical across two clean reruns. The frozen claim is limited to "
        "this computational object and its locked inputs; it does not convert R1 associations "
        "into experimental validation.",
        "",
    ]
    (output / "FINAL_REPORT.md").write_text("\n".join(rows), encoding="utf-8")


def manifest(output: Path, extra_inputs: list[Path]) -> None:
    paths = sorted(
        [path for path in output.iterdir() if path.is_file() and path.name != "OUTPUT_MANIFEST_SHA256.csv"]
        + extra_inputs,
        key=lambda path: str(path),
    )
    pd.DataFrame(
        [
            {
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "sha256": file_hash(path),
            }
            for path in paths
        ]
    ).to_csv(output / "OUTPUT_MANIFEST_SHA256.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=".")
    parser.add_argument(
        "--output",
        default="outputs/v7_8_0_latent_relation_guided_coupled_reconstruction_freeze_audit",
    )
    args = parser.parse_args()
    project = Path(args.project).resolve()
    output = (project / args.output).resolve()
    config_path = (
        project / "algorithm" / "experimental" / "v7_8_0_branch_prior_operational_config.json"
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config_hash = canonical_hash(config)
    runner_path = Path(__file__).resolve()
    started = time.time()

    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    clean_dirs = [output / "_clean_rerun_1", output / "_clean_rerun_2"]
    decisions = [one_run(project, directory, config, config_hash) for directory in clean_dirs]
    comparisons = []
    for name in CORE_OUTPUTS:
        left = clean_dirs[0] / name
        right = clean_dirs[1] / name
        comparisons.append(
            {
                "core_output": name,
                "clean_rerun_1_sha256": file_hash(left),
                "clean_rerun_2_sha256": file_hash(right),
                "hash_identical": file_hash(left) == file_hash(right),
            }
        )
    clean = pd.DataFrame(comparisons)
    clean_pass = bool(clean["hash_identical"].all())
    for name in CORE_OUTPUTS + ["FORMAL_INPUT_UNIVERSE_AND_PROGRAM_AUDIT.csv"]:
        shutil.copy2(clean_dirs[0] / name, output / name)
    clean.to_csv(output / "CLEAN_RERUN_HASH_COMPARISON.csv", index=False)

    decision = decisions[0]
    operational_pass = decision["operational_audit_status"] == "V780_BRANCH_PRIOR_OPERATIONAL_PASS"
    final_status = (
        "V7_8_0_LATENT_RELATION_GUIDED_COUPLED_TRAJECTORY_FROZEN"
        if operational_pass and clean_pass
        else "V780_BRANCH_PRIOR_NOT_OPERATIONAL"
    )
    final_decision = {
        **decision,
        "clean_rerun_core_hashes_identical": clean_pass,
        "automatic_parameter_retuning": False,
        "new_version_started": False,
        "final_status": final_status,
    }
    (output / "FINAL_METHOD_DECISION.json").write_text(
        json.dumps(final_decision, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    comparison = pd.read_csv(output / "A0_VS_RELATION_AWARE_SYSTEM_COMPARISON.csv")
    write_final_report(output, final_decision, comparison)
    (output / "RUN_STATUS.json").write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "final_status": final_status,
                "runtime_seconds": time.time() - started,
                "python": sys.version,
                "platform": platform.platform(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    manifest(output, [runner_path, config_path])
    print(f"[FINAL] {final_status}")


if __name__ == "__main__":
    main()
