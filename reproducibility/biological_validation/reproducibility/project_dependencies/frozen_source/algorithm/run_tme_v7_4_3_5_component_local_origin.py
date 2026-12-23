#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
NicheForest v7.4.3.5 — component-local origin recovery.

This layer is applied after v7.4.3.4.

It only revisits roots that:
1. contain a large independently supported raw-gate component; and
2. were rejected solely because the original root could not be connected
   to that component within the conservative two-edge bridge limit.

For such roots, the strongest root-conditioned node inside the component is
used as a component-local origin proxy.

This does not validate the original candidate root as the biological origin.
Newly retained roots remain Truth Level 1 structural candidates.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import networkx as nx
import numpy as np
import pandas as pd


METHOD = (
    "CASCAT-MR-CMI-E-Gate_"
    "v7.4.3.5_Component-Local-Origin"
)

DATASETS = (
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
)


# ---------------------------------------------------------------------
# Load the existing v7.4.3.4 implementation.
# ---------------------------------------------------------------------

BASE_FILE = Path(__file__).with_name(
    "run_tme_v7_4_3_4_multiroot_survival.py"
)

if not BASE_FILE.exists():
    raise FileNotFoundError(
        "Missing required v7.4.3.4 script:\n"
        f"{BASE_FILE}\n\n"
        "Place this v7.4.3.5 file in the same algorithm directory."
    )

_spec = importlib.util.spec_from_file_location(
    "nicheforest_v734",
    BASE_FILE,
)

if _spec is None or _spec.loader is None:
    raise ImportError(
        f"Unable to import {BASE_FILE}"
    )

base = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = base
_spec.loader.exec_module(base)

_original_evaluate_root = base.evaluate_root


@dataclass
class Config(base.Config):
    # A surrogate origin is a weaker claim than a directly connected root,
    # so it requires substantially more structural support.
    min_surrogate_nodes: int = 10
    min_surrogate_edges: int = 8

    # Most of the pre-gate candidate structure must survive the raw gate.
    min_surrogate_raw_gate_fraction: float = 0.80

    # The selected component must dominate that root's raw-gate structure.
    min_surrogate_component_fraction: float = 0.60

    # Root-internal percentile criteria.
    min_surrogate_component_membership_median: float = 0.35
    min_surrogate_origin_membership_percentile: float = 0.95

    # Membership and prior pseudotime contributions to origin selection.
    surrogate_membership_weight: float = 0.85
    surrogate_early_state_weight: float = 0.15


def numeric(
    value: Any,
    default: float = np.nan,
) -> float:
    try:
        value = float(value)

        if np.isfinite(value):
            return value
    except (TypeError, ValueError):
        pass

    return default


def root_subset(
    frame: pd.DataFrame,
    root_pos: int,
) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()

    if "root_pos" not in frame.columns:
        return frame.copy()

    return frame.loc[
        pd.to_numeric(
            frame["root_pos"],
            errors="coerce",
        ).fillna(-1).astype(int)
        == int(root_pos)
    ].copy()


def endpoint_name(
    node: int,
    edges: pd.DataFrame,
    membership: pd.DataFrame,
    root_pos: int,
) -> str:
    if not membership.empty:
        subset = membership.loc[
            (
                membership["root_pos"]
                == int(root_pos)
            )
            & (
                membership["node_id"]
                == int(node)
            )
        ]

        if (
            not subset.empty
            and "node_name"
            in subset.columns
        ):
            value = subset.iloc[0][
                "node_name"
            ]

            if pd.notna(value):
                return str(value)

    if not edges.empty:
        if "source_name" in edges.columns:
            subset = edges.loc[
                edges["source"].astype(int)
                == int(node)
            ]

            if not subset.empty:
                value = subset.iloc[0][
                    "source_name"
                ]

                if pd.notna(value):
                    return str(value)

        if "target_name" in edges.columns:
            subset = edges.loc[
                edges["target"].astype(int)
                == int(node)
            ]

            if not subset.empty:
                value = subset.iloc[0][
                    "target_name"
                ]

                if pd.notna(value):
                    return str(value)

    return f"MC{int(node):04d}"


def node_prior_pseudotime(
    edges: pd.DataFrame,
) -> dict[int, float]:
    values: dict[int, list[float]] = {}

    if edges.empty:
        return {}

    for row in edges.itertuples(
        index=False
    ):
        data = row._asdict()

        source = int(data["source"])
        target = int(data["target"])

        source_pt = numeric(
            data.get(
                "pseudotime_source",
                np.nan,
            )
        )

        target_pt = numeric(
            data.get(
                "pseudotime_target",
                np.nan,
            )
        )

        if np.isfinite(source_pt):
            values.setdefault(
                source,
                [],
            ).append(source_pt)

        if np.isfinite(target_pt):
            values.setdefault(
                target,
                [],
            ).append(target_pt)

    return {
        node: float(np.median(node_values))
        for node, node_values
        in values.items()
        if node_values
    }


def select_component_origin(
    component_nodes: set[int],
    component_edges: pd.DataFrame,
    membership_percentiles: dict[int, float],
    config: Config,
) -> tuple[int, float, str]:
    prior_pt = node_prior_pseudotime(
        component_edges
    )

    finite_pt = np.asarray(
        [
            value
            for node, value in prior_pt.items()
            if (
                node in component_nodes
                and np.isfinite(value)
            )
        ],
        dtype=float,
    )

    if len(finite_pt):
        pt_min = float(
            np.min(finite_pt)
        )
        pt_max = float(
            np.max(finite_pt)
        )
    else:
        pt_min = 0.0
        pt_max = 0.0

    rows = []

    for node in sorted(component_nodes):
        membership_score = (
            membership_percentiles.get(
                node,
                0.0,
            )
        )

        if (
            node in prior_pt
            and pt_max > pt_min
        ):
            early_score = 1.0 - (
                prior_pt[node] - pt_min
            ) / (pt_max - pt_min)
        else:
            early_score = 0.0

        score = (
            config.surrogate_membership_weight
            * membership_score
            + config.surrogate_early_state_weight
            * early_score
        )

        rows.append(
            (
                score,
                membership_score,
                early_score,
                node,
            )
        )

    rows.sort(
        reverse=True
    )

    (
        _,
        membership_score,
        early_score,
        selected_node,
    ) = rows[0]

    basis = (
        "root_membership_percentile"
        f"={membership_score:.6f};"
        "prior_early_state_score"
        f"={early_score:.6f}"
    )

    return (
        int(selected_node),
        float(membership_score),
        basis,
    )


def edge_weight(
    row: pd.Series,
) -> float:
    for column in (
        "cost_final",
        "edge_cost",
        "base_cost",
        "cost_base",
    ):
        if column in row.index:
            value = numeric(
                row[column]
            )

            if np.isfinite(value):
                return max(
                    value,
                    1e-9,
                )

    return 1.0


def swap_endpoint_columns(
    data: dict[str, Any],
) -> None:
    pairs = (
        ("source", "target"),
        ("source_name", "target_name"),
        (
            "A_source_root",
            "A_target_root",
        ),
        (
            "A_source",
            "A_target",
        ),
        (
            "membership_source",
            "membership_target",
        ),
        (
            "source_membership",
            "target_membership",
        ),
        (
            "pseudotime_source",
            "pseudotime_target",
        ),
    )

    for left, right in pairs:
        if (
            left in data
            and right in data
        ):
            data[left], data[right] = (
                data[right],
                data[left],
            )


def orient_tree_from_origin(
    tree_edges: pd.DataFrame,
    origin_node: int,
) -> pd.DataFrame:
    if tree_edges.empty:
        return tree_edges.copy()

    graph = nx.Graph()

    for index, row in tree_edges.iterrows():
        graph.add_edge(
            int(row["source"]),
            int(row["target"]),
            weight=edge_weight(row),
            row_index=index,
        )

    if origin_node not in graph:
        raise ValueError(
            "Selected component-local origin "
            f"{origin_node} is not in the tree."
        )

    distances = (
        nx.single_source_dijkstra_path_length(
            graph,
            origin_node,
            weight="weight",
        )
    )

    maximum_distance = max(
        distances.values(),
        default=0.0,
    )

    output_rows = []

    for _, row in tree_edges.iterrows():
        data = row.to_dict()

        source = int(
            data["source"]
        )
        target = int(
            data["target"]
        )

        source_distance = distances.get(
            source,
            np.inf,
        )
        target_distance = distances.get(
            target,
            np.inf,
        )

        if (
            source_distance
            > target_distance
        ):
            swap_endpoint_columns(data)

            source = int(
                data["source"]
            )
            target = int(
                data["target"]
            )

            source_distance = distances.get(
                source,
                np.inf,
            )
            target_distance = distances.get(
                target,
                np.inf,
            )

        if maximum_distance > 0:
            data[
                "pseudotime_source"
            ] = (
                source_distance
                / maximum_distance
            )

            data[
                "pseudotime_target"
            ] = (
                target_distance
                / maximum_distance
            )
        else:
            data[
                "pseudotime_source"
            ] = 0.0

            data[
                "pseudotime_target"
            ] = 0.0

        data["direction"] = (
            "component_local_origin_outward"
        )

        output_rows.append(data)

    return pd.DataFrame(
        output_rows
    )


def fallback_component_local_origin(
    dataset_dir: Path,
    root_row: pd.Series,
    pre_edges: pd.DataFrame,
    audit: pd.DataFrame,
    membership: pd.DataFrame,
    config: Config,
    original_summary: dict[str, Any],
) -> tuple[
    pd.DataFrame,
    dict[str, Any],
]:
    root_pos = int(
        root_row["root_pos"]
    )
    root_index = int(
        root_row["root_index"]
    )
    root_name = str(
        root_row["root_name"]
    )

    root_pre = root_subset(
        pre_edges,
        root_pos,
    )

    root_audit = root_subset(
        audit,
        root_pos,
    )

    merged = base.merge_edge_audit(
        root_pre,
        root_audit,
    )

    if merged.empty:
        return (
            pd.DataFrame(),
            original_summary,
        )

    raw_edges = merged.loc[
        merged["_raw_pass"]
    ].copy()

    raw_gate_fraction = (
        len(raw_edges)
        / max(len(merged), 1)
    )

    if (
        raw_gate_fraction
        < config.min_surrogate_raw_gate_fraction
    ):
        original_summary[
            "decision_reason"
        ] += (
            "; component-local origin rejected: "
            "raw_gate_fraction="
            f"{raw_gate_fraction:.3f}"
        )

        return (
            pd.DataFrame(),
            original_summary,
        )

    percentiles = (
        base.membership_percentiles(
            membership,
            root_pos,
        )
    )

    if not percentiles:
        original_summary[
            "decision_reason"
        ] += (
            "; component-local origin rejected: "
            "membership unavailable"
        )

        return (
            pd.DataFrame(),
            original_summary,
        )

    graph = base.graph_from_edges(
        raw_edges
    )

    if not graph.number_of_nodes():
        return (
            pd.DataFrame(),
            original_summary,
        )

    candidates = []

    for component in nx.connected_components(
        graph
    ):
        component_nodes = set(
            map(int, component)
        )

        component_edges = raw_edges.loc[
            raw_edges["source"].isin(
                component_nodes
            )
            & raw_edges["target"].isin(
                component_nodes
            )
        ].copy()

        membership_values = [
            percentiles[node]
            for node in component_nodes
            if node in percentiles
        ]

        membership_median = (
            float(
                np.median(
                    membership_values
                )
            )
            if membership_values
            else np.nan
        )

        component_fraction = (
            len(component_edges)
            / max(len(raw_edges), 1)
        )

        if (
            len(component_nodes)
            < config.min_surrogate_nodes
        ):
            continue

        if (
            len(component_edges)
            < config.min_surrogate_edges
        ):
            continue

        if (
            component_fraction
            < config.min_surrogate_component_fraction
        ):
            continue

        if (
            not np.isfinite(
                membership_median
            )
            or membership_median
            < config.min_surrogate_component_membership_median
        ):
            continue

        candidates.append(
            {
                "nodes": component_nodes,
                "edges": component_edges,
                "membership_median": (
                    membership_median
                ),
                "component_fraction": (
                    component_fraction
                ),
            }
        )

    if not candidates:
        original_summary[
            "decision_reason"
        ] += (
            "; component-local origin rejected: "
            "no dominant high-membership component"
        )

        return (
            pd.DataFrame(),
            original_summary,
        )

    candidates.sort(
        key=lambda item: (
            len(item["edges"]),
            len(item["nodes"]),
            item["membership_median"],
        ),
        reverse=True,
    )

    selected = candidates[0]

    (
        surrogate_index,
        surrogate_percentile,
        surrogate_basis,
    ) = select_component_origin(
        selected["nodes"],
        selected["edges"],
        percentiles,
        config,
    )

    if (
        surrogate_percentile
        < config.min_surrogate_origin_membership_percentile
    ):
        original_summary[
            "decision_reason"
        ] += (
            "; component-local origin rejected: "
            "surrogate membership percentile="
            f"{surrogate_percentile:.3f}"
        )

        return (
            pd.DataFrame(),
            original_summary,
        )

    tree = base.make_tree(
        selected["edges"]
    )

    tree = orient_tree_from_origin(
        tree,
        surrogate_index,
    )

    surrogate_name = endpoint_name(
        surrogate_index,
        selected["edges"],
        membership,
        root_pos,
    )

    # The effective graph root is now the component-local origin proxy.
    tree = base.ensure_root_metadata(
        tree,
        root_pos,
        surrogate_index,
        surrogate_name,
    )

    tree["root_prior_index"] = (
        root_index
    )
    tree["root_prior_id"] = (
        root_name
    )

    tree["effective_root_index"] = (
        surrogate_index
    )
    tree["effective_root_id"] = (
        surrogate_name
    )

    tree["root_anchor_mode"] = (
        "component_local_origin_proxy"
    )

    tree[
        "original_root_attachment_status"
    ] = (
        "UNRESOLVED_ORIGINAL_ROOT_ATTACHMENT"
    )

    tree[
        "component_local_origin_basis"
    ] = surrogate_basis

    tree[
        "multiroot_survival_status"
    ] = (
        "ACCEPTED_COMPONENT_LOCAL_ORIGIN"
    )

    tree[
        "multiroot_survival_method"
    ] = METHOD

    retained_nodes = base.node_set(
        tree
    )

    confidence_column = (
        base.first_column(
            selected["edges"],
            ("edge_confidence",),
        )
    )

    confidence_median = (
        float(
            pd.to_numeric(
                selected["edges"][
                    confidence_column
                ],
                errors="coerce",
            ).median()
        )
        if confidence_column is not None
        else 0.0
    )

    survival_score = (
        len(tree)
        + 0.25 * len(retained_nodes)
        + 5.0 * (
            confidence_median
            if np.isfinite(
                confidence_median
            )
            else 0.0
        )
        + 3.0
        * selected["component_fraction"]
    )

    summary = {
        **original_summary,
        "decision": "KEEP",
        "decision_reason": (
            "dominant independently supported "
            "raw-gate component retained with "
            "component-local origin proxy"
        ),
        "pre_edges": int(
            len(merged)
        ),
        "raw_gate_edges": int(
            len(raw_edges)
        ),
        "retained_nodes": int(
            len(retained_nodes)
        ),
        "retained_edges": int(
            len(tree)
        ),
        "bridge_edges": 0,
        "truth_level_v7_4_3_4": 1,
        "survival_score": (
            survival_score
        ),
        "was_v7_4_3_3_accepted": False,
        "root_anchor_mode": (
            "component_local_origin_proxy"
        ),
        "root_prior_index": (
            root_index
        ),
        "root_prior_name": (
            root_name
        ),
        "effective_root_index": (
            surrogate_index
        ),
        "effective_root_name": (
            surrogate_name
        ),
        "surrogate_membership_percentile": (
            surrogate_percentile
        ),
        "component_membership_percentile_median": (
            selected["membership_median"]
        ),
        "component_raw_gate_fraction": (
            raw_gate_fraction
        ),
        "selected_component_fraction": (
            selected["component_fraction"]
        ),
        "component_local_origin_basis": (
            surrogate_basis
        ),
    }

    return tree, summary


def evaluate_root_v735(
    dataset_dir: Path,
    root_row: pd.Series,
    pre_edges: pd.DataFrame,
    audit: pd.DataFrame,
    current_final: pd.DataFrame,
    membership: pd.DataFrame,
    root_validity: dict[int, dict[str, Any]],
    config: Config,
) -> tuple[
    pd.DataFrame,
    dict[str, Any],
]:
    tree, summary = _original_evaluate_root(
        dataset_dir,
        root_row,
        pre_edges,
        audit,
        current_final,
        membership,
        root_validity,
        config,
    )

    if summary.get(
        "decision"
    ) == "KEEP":
        return tree, summary

    reason = str(
        summary.get(
            "decision_reason",
            "",
        )
    ).lower()

    # Only revisit the exact bottleneck exposed by the v7.4.3.4 run.
    if (
        "root attachment rejected"
        not in reason
        or "no bridge path within maximum length"
        not in reason
    ):
        return tree, summary

    return fallback_component_local_origin(
        dataset_dir,
        root_row,
        pre_edges,
        audit,
        membership,
        config,
        summary,
    )


def update_truth_metadata(
    output_dir: Path,
) -> None:
    survival = base.read_csv(
        output_dir
        / "multiroot_survival_by_root.csv"
    )

    if survival.empty:
        return

    new_roots = survival.loc[
        (
            survival["decision"]
            .astype(str)
            == "KEEP"
        )
        & (
            survival.get(
                "root_anchor_mode",
                pd.Series(
                    "",
                    index=survival.index,
                ),
            )
            .astype(str)
            == "component_local_origin_proxy"
        )
    ].copy()

    if new_roots.empty:
        return

    truth_path = (
        output_dir
        / "trajectory_truth_gate_by_root.csv"
    )

    truth = base.read_csv(
        truth_path
    )

    if truth_path.exists():
        shutil.copy2(
            truth_path,
            output_dir
            / (
                "trajectory_truth_gate_by_root_"
                "v7_4_3_3_original.csv"
            ),
        )

    if truth.empty:
        truth = pd.DataFrame(
            {
                "root_pos": new_roots[
                    "root_pos"
                ].astype(int)
            }
        )

    for column, default in (
        ("root_name", ""),
        ("truth_level", 0),
        ("truth_level_label", ""),
        ("trajectory_truth_status", ""),
        ("truth_gate_reasons", ""),
        ("n_truth_gate_edges", 0),
        ("root_anchor_mode", ""),
        ("root_prior_name", ""),
        ("root_prior_index", -1),
        ("effective_root_name", ""),
        ("effective_root_index", -1),
    ):
        if column not in truth.columns:
            truth[column] = default

    truth["root_pos"] = pd.to_numeric(
        truth["root_pos"],
        errors="coerce",
    ).fillna(-1).astype(int)

    for row in new_roots.itertuples(
        index=False
    ):
        data = row._asdict()
        root_pos = int(
            data["root_pos"]
        )

        matched = truth.index[
            truth["root_pos"]
            == root_pos
        ].tolist()

        if not matched:
            new_row = {
                column: np.nan
                for column in truth.columns
            }

            new_row["root_pos"] = (
                root_pos
            )

            truth = pd.concat(
                [
                    truth,
                    pd.DataFrame(
                        [new_row]
                    ),
                ],
                ignore_index=True,
            )

            matched = [
                truth.index[-1]
            ]

        index = matched[0]

        effective_name = str(
            data.get(
                "effective_root_name",
                "",
            )
        )

        truth.loc[
            index,
            "root_name",
        ] = effective_name

        truth.loc[
            index,
            "truth_level",
        ] = 1

        truth.loc[
            index,
            "truth_level_label",
        ] = (
            "Level 1 - structurally plausible "
            "component-local origin proxy"
        )

        truth.loc[
            index,
            "trajectory_truth_status",
        ] = (
            "structurally_plausible_"
            "component_local_origin_proxy"
        )

        truth.loc[
            index,
            "truth_gate_reasons",
        ] = (
            "dominant root-conditioned "
            "raw-gate component retained; "
            "original root attachment unresolved"
        )

        truth.loc[
            index,
            "n_truth_gate_edges",
        ] = int(
            data.get(
                "retained_edges",
                0,
            )
        )

        truth.loc[
            index,
            "root_anchor_mode",
        ] = (
            "component_local_origin_proxy"
        )

        truth.loc[
            index,
            "root_prior_name",
        ] = str(
            data.get(
                "root_prior_name",
                "",
            )
        )

        truth.loc[
            index,
            "root_prior_index",
        ] = int(
            data.get(
                "root_prior_index",
                -1,
            )
        )

        truth.loc[
            index,
            "effective_root_name",
        ] = effective_name

        truth.loc[
            index,
            "effective_root_index",
        ] = int(
            data.get(
                "effective_root_index",
                -1,
            )
        )

    base.write_csv(
        truth,
        truth_path,
    )

    update_resolved_roots(
        output_dir,
        new_roots,
    )

    update_validation_overview(
        output_dir,
        truth,
    )

    update_dataset_run_summary(
        output_dir,
        new_roots,
    )


def update_resolved_roots(
    output_dir: Path,
    new_roots: pd.DataFrame,
) -> None:
    path = (
        output_dir
        / "resolved_roots.csv"
    )

    resolved = base.read_csv(path)

    if resolved.empty:
        return

    shutil.copy2(
        path,
        output_dir
        / "resolved_roots_v7_4_3_3_original.csv",
    )

    if (
        "root_prior_name_v7_4_3_5"
        not in resolved.columns
    ):
        resolved[
            "root_prior_name_v7_4_3_5"
        ] = ""

    if (
        "root_prior_index_v7_4_3_5"
        not in resolved.columns
    ):
        resolved[
            "root_prior_index_v7_4_3_5"
        ] = -1

    if (
        "root_anchor_mode"
        not in resolved.columns
    ):
        resolved[
            "root_anchor_mode"
        ] = ""

    root_pos_column = (
        "root_pos"
        if "root_pos"
        in resolved.columns
        else None
    )

    index_columns = [
        column
        for column in (
            "subset_index",
            "resolved_index",
            "resolved_metacell_index",
            "root_index",
        )
        if column in resolved.columns
    ]

    name_columns = [
        column
        for column in (
            "subset_obs_name",
            "resolved_obs_name",
            "resolved_metacell_id",
            "root_name",
        )
        if column in resolved.columns
    ]

    for row in new_roots.itertuples(
        index=False
    ):
        data = row._asdict()
        root_pos = int(
            data["root_pos"]
        )

        if root_pos_column is not None:
            matched = resolved.index[
                pd.to_numeric(
                    resolved[
                        root_pos_column
                    ],
                    errors="coerce",
                ).fillna(-1).astype(int)
                == root_pos
            ].tolist()
        else:
            matched = (
                [root_pos]
                if root_pos
                < len(resolved)
                else []
            )

        if not matched:
            continue

        index = matched[0]

        resolved.loc[
            index,
            "root_prior_name_v7_4_3_5",
        ] = str(
            data.get(
                "root_prior_name",
                "",
            )
        )

        resolved.loc[
            index,
            "root_prior_index_v7_4_3_5",
        ] = int(
            data.get(
                "root_prior_index",
                -1,
            )
        )

        resolved.loc[
            index,
            "root_anchor_mode",
        ] = (
            "component_local_origin_proxy"
        )

        for column in index_columns:
            resolved.loc[
                index,
                column,
            ] = int(
                data.get(
                    "effective_root_index",
                    -1,
                )
            )

        for column in name_columns:
            resolved.loc[
                index,
                column,
            ] = str(
                data.get(
                    "effective_root_name",
                    "",
                )
            )

    base.write_csv(
        resolved,
        path,
    )


def update_validation_overview(
    output_dir: Path,
    truth: pd.DataFrame,
) -> None:
    path = (
        output_dir
        / "truth_first_validation_overview.csv"
    )

    overview = base.read_csv(path)

    if path.exists():
        shutil.copy2(
            path,
            output_dir
            / (
                "truth_first_validation_overview_"
                "v7_4_3_3_original.csv"
            ),
        )

    levels = pd.to_numeric(
        truth.get(
            "truth_level",
            pd.Series(dtype=float),
        ),
        errors="coerce",
    ).fillna(0).astype(int)

    final_edges = base.read_csv(
        output_dir
        / "final_selected_backbone_tree_edges.csv"
    )

    status = (
        "PASS"
        if not final_edges.empty
        else "NO_VALID_FINAL_TREE"
    )

    updates = {
        "method": METHOD,
        "n_level0_insufficient_support": int(
            (levels == 0).sum()
        ),
        "n_level1_structurally_plausible": int(
            (levels == 1).sum()
        ),
        "n_level2_process_supported": int(
            (levels == 2).sum()
        ),
        "n_level3_external_supported": int(
            (levels >= 3).sum()
        ),
        "n_final_roots": (
            int(
                final_edges[
                    "root_pos"
                ].nunique()
            )
            if (
                not final_edges.empty
                and "root_pos"
                in final_edges.columns
            )
            else 0
        ),
        "n_final_edges": int(
            len(final_edges)
        ),
        "overall_truth_first_status": (
            status
        ),
    }

    if overview.empty:
        overview = pd.DataFrame(
            [updates]
        )
    else:
        for column, value in updates.items():
            overview.loc[
                0,
                column,
            ] = value

    base.write_csv(
        overview,
        path,
    )


def update_dataset_run_summary(
    output_dir: Path,
    new_roots: pd.DataFrame,
) -> None:
    source_path = (
        output_dir
        / "run_summary.json"
    )

    if source_path.exists():
        shutil.copy2(
            source_path,
            output_dir
            / "run_summary_v7_4_3_3_original.json",
        )

        try:
            summary = json.loads(
                source_path.read_text(
                    encoding="utf-8"
                )
            )
        except Exception:
            summary = {}
    else:
        summary = {}

    final_edges = base.read_csv(
        output_dir
        / "final_selected_backbone_tree_edges.csv"
    )

    summary["method"] = METHOD
    summary["version"] = "v7.4.3.5"
    summary[
        "component_local_origin_enabled"
    ] = True

    summary[
        "component_local_origin_root_count"
    ] = int(
        len(new_roots)
    )

    summary[
        "component_local_origin_roots"
    ] = (
        new_roots[
            "effective_root_name"
        ].astype(str).tolist()
        if "effective_root_name"
        in new_roots.columns
        else []
    )

    summary[
        "final_root_count"
    ] = (
        int(
            final_edges[
                "root_pos"
            ].nunique()
        )
        if (
            not final_edges.empty
            and "root_pos"
            in final_edges.columns
        )
        else 0
    )

    summary[
        "final_edge_count"
    ] = int(
        len(final_edges)
    )

    summary[
        "component_local_origin_limitation"
    ] = (
        "The original candidate root was not "
        "connected to the retained component. "
        "The effective root is a component-local "
        "origin proxy and remains Truth Level 1."
    )

    source_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--project-root",
        default=".",
    )

    parser.add_argument(
        "--source-root",
        default=(
            "outputs/"
            "tme_v7_4_3_3_"
            "anchor_bridge_all7"
        ),
    )

    parser.add_argument(
        "--output-root",
        default=(
            "outputs/"
            "tme_v7_4_3_5_"
            "component_local_origin_all7"
        ),
    )

    parser.add_argument(
        "--datasets",
        nargs="*",
        default=list(DATASETS),
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    project_root = Path(
        args.project_root
    ).resolve()

    source_root = (
        project_root
        / args.source_root
    ).resolve()

    output_root = (
        project_root
        / args.output_root
    ).resolve()

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = Config()

    # Replace only the root evaluation stage.
    base.evaluate_root = (
        evaluate_root_v735
    )
    base.METHOD = METHOD

    summaries = []
    failures = []

    for dataset in args.datasets:
        print(
            f"[START] {dataset}",
            flush=True,
        )

        try:
            summary = base.process_dataset(
                source_root / dataset,
                output_root / dataset,
                config,
            )

            update_truth_metadata(
                output_root / dataset
            )

            # Reload information after metadata repair.
            root_audit = base.read_csv(
                output_root
                / dataset
                / "multiroot_survival_by_root.csv"
            )

            component_local_count = int(
                (
                    root_audit.get(
                        "root_anchor_mode",
                        pd.Series(
                            "",
                            index=root_audit.index,
                        ),
                    ).astype(str)
                    == "component_local_origin_proxy"
                ).sum()
            )

            summary[
                "component_local_origin_root_count"
            ] = component_local_count

            summaries.append(summary)

            print(
                f"[PASS] {dataset}: "
                f"roots "
                f"{summary['v7_4_3_3_final_root_count']}"
                f" -> "
                f"{summary['v7_4_3_4_final_root_count']}; "
                f"component_local="
                f"{component_local_count}; "
                f"edges="
                f"{summary['final_edge_count']}",
                flush=True,
            )

        except Exception as error:
            failures.append(
                {
                    "dataset": dataset,
                    "error_type": (
                        type(error).__name__
                    ),
                    "error": str(error),
                    "traceback": (
                        traceback.format_exc(
                            limit=15
                        )
                    ),
                }
            )

            print(
                f"[FAILED] {dataset}: "
                f"{type(error).__name__}: "
                f"{error}",
                flush=True,
            )

    master = pd.DataFrame(
        summaries
    )

    if not master.empty:
        base.write_csv(
            master,
            output_root
            / "MASTER_COMPONENT_LOCAL_ORIGIN_QC.csv",
        )

    if failures:
        base.write_csv(
            pd.DataFrame(failures),
            output_root
            / "COMPONENT_LOCAL_ORIGIN_FAILURES.csv",
        )

    report = [
        "# NicheForest v7.4.3.5 "
        "component-local origin report",
        "",
        "| Dataset | Previous roots | "
        "v7.4.3.5 roots | "
        "Component-local roots | "
        "Nodes | Edges |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for summary in summaries:
        report.append(
            f"| {summary['dataset']} | "
            f"{summary['v7_4_3_3_final_root_count']} | "
            f"{summary['v7_4_3_4_final_root_count']} | "
            f"{summary.get('component_local_origin_root_count', 0)} | "
            f"{summary['final_node_count']} | "
            f"{summary['final_edge_count']} |"
        )

    (
        output_root
        / "COMPONENT_LOCAL_ORIGIN_REPORT.md"
    ).write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print(
        f"[REPORT] {output_root}"
    )

    if failures:
        print(
            f"[FINAL] FAIL "
            f"({len(summaries)}/"
            f"{len(args.datasets)})"
        )
        return 1

    print(
        f"[FINAL] PASS "
        f"({len(summaries)}/"
        f"{len(args.datasets)})"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())