#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
NicheForest v7.4.3.4 — evidence-bounded multi-root survival.

修复目标
--------
解决多个候选 root 在 Truth-First 后期系统性坍缩为单 root 的问题。

核心变化
--------
1. 每个 root 独立评估，不要求节点由该 root winner-take-all 占有；
2. 使用 root 内部 membership percentile，而不是不同 root 之间的绝对概率；
3. 独立保留通过 raw Truth-First gate 的可靠组件；
4. 最多允许两条高证据近根连接边；
5. 只在每棵 root-specific tree 建成后进行重复树删除；
6. 完整保留 v7.4.3.3 已经接受的 root；
7. 不强制生成指定数量的 roots。

新保留的 root 最多属于 Truth Level 1：
structurally plausible root-conditioned trajectory candidate。
"""

from __future__ import annotations

import argparse
import json
import shutil
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import networkx as nx
import numpy as np
import pandas as pd


METHOD = "CASCAT-MR-CMI-E-Gate_v7.4.3.4_Multi-Root-Survival"

DATASETS = (
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
)


@dataclass
class Config:
    max_bridge_edges: int = 2

    min_component_nodes: int = 4
    min_component_edges: int = 3
    min_raw_pass_fraction: float = 0.15

    # Root 内相对 membership，而不是跨 root 的绝对阈值。
    min_component_membership_percentile: float = 0.35
    min_bridge_membership_percentile: float = 0.25

    min_bridge_confidence: float = 0.70
    min_bridge_stability: float = 0.40
    min_bridge_sglobal: float = 0.45
    min_bridge_sglobal_ratio: float = 0.90
    max_bridge_cost_ratio: float = 2.00

    duplicate_node_jaccard: float = 0.90
    duplicate_edge_jaccard: float = 0.80


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )


def first_column(
    frame: pd.DataFrame,
    candidates: Iterable[str],
) -> Optional[str]:
    lower = {
        str(column).strip().lower(): str(column)
        for column in frame.columns
    }

    for candidate in candidates:
        if candidate in frame.columns:
            return candidate

        matched = lower.get(candidate.lower())

        if matched is not None:
            return matched

    return None


def to_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if value is None:
        return False

    if isinstance(value, float) and np.isnan(value):
        return False

    return str(value).strip().lower() in {
        "1",
        "true",
        "t",
        "yes",
        "y",
        "pass",
        "passed",
    }


def to_number(
    value: Any,
    default: float = np.nan,
) -> float:
    try:
        result = float(value)

        if np.isfinite(result):
            return result

    except (TypeError, ValueError):
        pass

    return default


def edge_key(
    source: Any,
    target: Any,
) -> tuple[int, int]:
    source = int(source)
    target = int(target)

    return (
        (source, target)
        if source <= target
        else (target, source)
    )


def prepare_edges(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()

    required = {"source", "target"}

    if not required.issubset(frame.columns):
        raise ValueError(
            "Edge table is missing source/target columns."
        )

    output = frame.copy()

    output["source"] = pd.to_numeric(
        output["source"],
        errors="raise",
    ).astype(int)

    output["target"] = pd.to_numeric(
        output["target"],
        errors="raise",
    ).astype(int)

    keys = [
        edge_key(source, target)
        for source, target in zip(
            output["source"],
            output["target"],
        )
    ]

    output["_edge_u"] = [key[0] for key in keys]
    output["_edge_v"] = [key[1] for key in keys]

    if "root_pos" in output.columns:
        output["root_pos"] = pd.to_numeric(
            output["root_pos"],
            errors="coerce",
        ).fillna(-1).astype(int)

    return output


def find_existing_file(
    directory: Path,
    filenames: Iterable[str],
) -> Optional[Path]:
    for filename in filenames:
        path = directory / filename

        if path.exists():
            return path

    return None


def load_pre_truth_edges(
    dataset_dir: Path,
) -> tuple[pd.DataFrame, str]:
    path = find_existing_file(
        dataset_dir,
        (
            "pre_truth_gate_backbone_tree_edges.csv",
            "pre_truth_gate_full_tree_edges.csv",
            "interaction_v2_backbone_tree_edges.csv",
            "final_selected_full_tree_edges.csv",
            "initial_backbone_root_specific_tree_edges.csv",
        ),
    )

    if path is None:
        return pd.DataFrame(), ""

    return prepare_edges(read_csv(path)), path.name


def load_membership(
    dataset_dir: Path,
) -> tuple[pd.DataFrame, str]:
    filenames = (
        "membership_A_sharp_final.csv",
        "membership_A_sharp.csv",
        "membership_A_bio_final.csv",
        "membership_A_bio.csv",
        "soft_membership.csv",
    )

    for filename in filenames:
        frame = read_csv(dataset_dir / filename)

        if frame.empty:
            continue

        node_column = first_column(
            frame,
            (
                "node_id",
                "node_index",
                "metacell_index",
            ),
        )

        value_column = first_column(
            frame,
            (
                "A_sharp",
                "A_bio",
                "A_ik",
                "membership",
                "probability",
            ),
        )

        if (
            node_column is None
            or value_column is None
            or "root_pos" not in frame.columns
        ):
            continue

        output = frame.copy()

        output["node_id"] = pd.to_numeric(
            output[node_column],
            errors="coerce",
        )

        output["root_pos"] = pd.to_numeric(
            output["root_pos"],
            errors="coerce",
        )

        output["membership_value"] = pd.to_numeric(
            output[value_column],
            errors="coerce",
        ).fillna(0.0)

        output = output.dropna(
            subset=[
                "node_id",
                "root_pos",
            ]
        )

        output["node_id"] = output["node_id"].astype(int)
        output["root_pos"] = output["root_pos"].astype(int)

        return output, filename

    return pd.DataFrame(), ""


def load_roots(
    dataset_dir: Path,
    pre_edges: pd.DataFrame,
    membership: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    resolved = read_csv(
        dataset_dir / "resolved_roots.csv"
    )

    if not resolved.empty:
        root_pos_column = first_column(
            resolved,
            ("root_pos",),
        )

        root_index_column = first_column(
            resolved,
            (
                "subset_index",
                "resolved_index",
                "resolved_metacell_index",
                "root_index",
            ),
        )

        root_name_column = first_column(
            resolved,
            (
                "subset_obs_name",
                "resolved_obs_name",
                "resolved_metacell_id",
                "root_name",
            ),
        )

        for position, row in resolved.reset_index(
            drop=True
        ).iterrows():
            root_pos = (
                int(row[root_pos_column])
                if (
                    root_pos_column is not None
                    and pd.notna(row[root_pos_column])
                )
                else int(position)
            )

            root_index = (
                int(row[root_index_column])
                if (
                    root_index_column is not None
                    and pd.notna(row[root_index_column])
                )
                else -1
            )

            root_name = (
                str(row[root_name_column])
                if (
                    root_name_column is not None
                    and pd.notna(row[root_name_column])
                )
                else f"R{root_pos}"
            )

            rows.append(
                {
                    "root_pos": root_pos,
                    "root_index": root_index,
                    "root_name": root_name,
                }
            )

    if not membership.empty:
        columns = [
            column
            for column in (
                "root_pos",
                "root_index",
                "root_name",
                "root_id",
            )
            if column in membership.columns
        ]

        if "root_pos" in columns:
            root_metadata = (
                membership[columns]
                .drop_duplicates("root_pos")
                .sort_values("root_pos")
            )

            for row in root_metadata.itertuples(
                index=False
            ):
                data = row._asdict()

                rows.append(
                    {
                        "root_pos": int(
                            data["root_pos"]
                        ),
                        "root_index": (
                            int(data["root_index"])
                            if (
                                "root_index" in data
                                and pd.notna(
                                    data["root_index"]
                                )
                            )
                            else -1
                        ),
                        "root_name": str(
                            data.get(
                                "root_name",
                                data.get(
                                    "root_id",
                                    f"R{data['root_pos']}",
                                ),
                            )
                        ),
                    }
                )

    if (
        not rows
        and not pre_edges.empty
        and "root_pos" in pre_edges.columns
    ):
        for root_pos, group in pre_edges.groupby(
            "root_pos",
            sort=True,
        ):
            name_column = first_column(
                group,
                ("root_id", "root_name"),
            )

            index_column = first_column(
                group,
                ("root_index",),
            )

            rows.append(
                {
                    "root_pos": int(root_pos),
                    "root_index": (
                        int(group.iloc[0][index_column])
                        if index_column is not None
                        else -1
                    ),
                    "root_name": (
                        str(group.iloc[0][name_column])
                        if name_column is not None
                        else f"R{root_pos}"
                    ),
                }
            )

    if not rows:
        return pd.DataFrame()

    return (
        pd.DataFrame(rows)
        .drop_duplicates(
            "root_pos",
            keep="last",
        )
        .sort_values("root_pos")
        .reset_index(drop=True)
    )


def load_root_validity(
    dataset_dir: Path,
) -> dict[int, dict[str, Any]]:
    frame = read_csv(
        dataset_dir / "root_validity_audit.csv"
    )

    if (
        frame.empty
        or "root_pos" not in frame.columns
    ):
        return {}

    result: dict[int, dict[str, Any]] = {}

    for row in frame.itertuples(index=False):
        data = row._asdict()

        result[int(data["root_pos"])] = data

    return result


def root_hard_failure(
    validity: dict[str, Any],
) -> tuple[bool, str]:
    if not validity:
        return False, ""

    status = str(
        validity.get(
            "root_validity_status",
            "",
        )
    ).lower()

    reasons = str(
        validity.get(
            "root_hard_fail_reasons",
            validity.get(
                "hard_fail_reasons",
                "",
            ),
        )
    ).lower()

    hard_tokens = (
        "invalid_root",
        "root_type_incompatible",
        "projection_hard_fail",
        "no_anchor",
        "hard_fail",
    )

    hard_failure = (
        status in {
            "invalid",
            "rejected",
            "hard_fail",
        }
        or any(
            token in reasons
            for token in hard_tokens
        )
    )

    return hard_failure, reasons


def membership_percentiles(
    membership: pd.DataFrame,
    root_pos: int,
) -> dict[int, float]:
    if membership.empty:
        return {}

    subset = membership.loc[
        membership["root_pos"] == int(root_pos),
        [
            "node_id",
            "membership_value",
        ],
    ].copy()

    if subset.empty:
        return {}

    subset["membership_percentile"] = (
        subset["membership_value"].rank(
            method="average",
            pct=True,
        )
    )

    return dict(
        zip(
            subset["node_id"].astype(int),
            subset[
                "membership_percentile"
            ].astype(float),
        )
    )


def merge_edge_audit(
    pre_edges: pd.DataFrame,
    audit: pd.DataFrame,
) -> pd.DataFrame:
    if pre_edges.empty:
        return pre_edges.copy()

    output = pre_edges.copy()

    if audit.empty:
        output["_raw_pass"] = False
        output["_final_pass"] = False
        return output

    keys = ["_edge_u", "_edge_v"]

    if (
        "root_pos" in output.columns
        and "root_pos" in audit.columns
    ):
        keys = ["root_pos"] + keys

    audit_columns = keys + [
        column
        for column in (
            "edge_truth_gate_pass_raw",
            "edge_truth_gate_root_connected",
            "edge_truth_gate_pass",
            "edge_truth_gate_reasons",
            "edge_confidence",
            "edge_stability_recurrence",
            "S_global",
            "cost_final",
            "edge_cost",
        )
        if (
            column in audit.columns
            and column not in keys
        )
    ]

    audit_subset = (
        audit[audit_columns]
        .drop_duplicates(
            keys,
            keep="last",
        )
    )

    output = output.merge(
        audit_subset,
        on=keys,
        how="left",
        suffixes=("", "_audit"),
    )

    raw_column = first_column(
        output,
        (
            "edge_truth_gate_pass_raw",
            "edge_truth_gate_pass_raw_audit",
        ),
    )

    final_column = first_column(
        output,
        (
            "edge_truth_gate_pass",
            "edge_truth_gate_pass_audit",
        ),
    )

    output["_raw_pass"] = (
        output[raw_column].map(to_bool)
        if raw_column is not None
        else False
    )

    output["_final_pass"] = (
        output[final_column].map(to_bool)
        if final_column is not None
        else output["_raw_pass"]
    )

    return output


def metric(
    row: pd.Series,
    candidates: Iterable[str],
) -> float:
    for column in candidates:
        if column in row.index:
            value = to_number(row[column])

            if np.isfinite(value):
                return value

    return np.nan


def graph_from_edges(
    frame: pd.DataFrame,
) -> nx.Graph:
    graph = nx.Graph()

    if frame.empty:
        return graph

    for row in frame.itertuples(index=False):
        graph.add_edge(
            int(row.source),
            int(row.target),
        )

    return graph


def node_set(frame: pd.DataFrame) -> set[int]:
    if frame.empty:
        return set()

    return (
        set(frame["source"].astype(int))
        | set(frame["target"].astype(int))
    )


def edge_set(
    frame: pd.DataFrame,
) -> set[tuple[int, int]]:
    if frame.empty:
        return set()

    return {
        edge_key(source, target)
        for source, target in zip(
            frame["source"],
            frame["target"],
        )
    }


def jaccard(
    left: set[Any],
    right: set[Any],
) -> float:
    union = left | right

    return (
        float(len(left & right) / len(union))
        if union
        else 0.0
    )


def root_anchor_nodes(
    dataset_dir: Path,
    root_pos: int,
    root_index: int,
    membership_percentile: dict[int, float],
) -> set[int]:
    anchors: set[int] = set()

    if root_index >= 0:
        anchors.add(root_index)

    filenames = (
        "root_anchor_sets.csv",
        "root_anchor_set_membership.csv",
        "root_anchor_audit.csv",
        "root_anchor_nodes.csv",
    )

    for filename in filenames:
        frame = read_csv(
            dataset_dir / filename
        )

        if frame.empty:
            continue

        root_column = first_column(
            frame,
            ("root_pos",),
        )

        node_column = first_column(
            frame,
            (
                "node_id",
                "anchor_node_id",
                "anchor_index",
                "metacell_index",
            ),
        )

        active_column = first_column(
            frame,
            (
                "is_anchor",
                "selected",
                "anchor_selected",
            ),
        )

        if (
            root_column is None
            or node_column is None
        ):
            continue

        subset = frame.loc[
            pd.to_numeric(
                frame[root_column],
                errors="coerce",
            ).fillna(-1).astype(int)
            == int(root_pos)
        ].copy()

        if active_column is not None:
            subset = subset.loc[
                subset[active_column].map(
                    to_bool
                )
            ]

        anchors.update(
            pd.to_numeric(
                subset[node_column],
                errors="coerce",
            )
            .dropna()
            .astype(int)
            .tolist()
        )

    # 仅作为 anchor proxy，而不是普通 basin 节点：
    # root 内 membership 位于最顶部 0.5%。
    anchors.update(
        node
        for node, percentile
        in membership_percentile.items()
        if percentile >= 0.995
    )

    return anchors


def bridge_edge_allowed(
    row: pd.Series,
    root_reference: pd.DataFrame,
    membership_percentile: dict[int, float],
    config: Config,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []

    confidence = metric(
        row,
        (
            "edge_confidence",
            "edge_confidence_audit",
        ),
    )

    stability = metric(
        row,
        (
            "edge_stability_recurrence",
        ),
    )

    s_global = metric(
        row,
        (
            "S_global_audit",
            "S_global",
        ),
    )

    cost = metric(
        row,
        (
            "cost_final",
            "edge_cost",
        ),
    )

    reference_s = pd.to_numeric(
        root_reference.get(
            "S_global",
            pd.Series(dtype=float),
        ),
        errors="coerce",
    ).dropna()

    adaptive_s_floor = (
        config.min_bridge_sglobal
    )

    if len(reference_s):
        adaptive_s_floor = max(
            adaptive_s_floor,
            config.min_bridge_sglobal_ratio
            * float(reference_s.median()),
        )

    reference_cost = pd.to_numeric(
        root_reference.get(
            "cost_final",
            root_reference.get(
                "edge_cost",
                pd.Series(dtype=float),
            ),
        ),
        errors="coerce",
    ).dropna()

    maximum_cost = np.inf

    if len(reference_cost):
        maximum_cost = (
            config.max_bridge_cost_ratio
            * max(
                float(reference_cost.median()),
                1e-9,
            )
        )

    if (
        not np.isfinite(confidence)
        or confidence
        < config.min_bridge_confidence
    ):
        reasons.append("low_or_missing_confidence")

    if (
        not np.isfinite(stability)
        or stability
        < config.min_bridge_stability
    ):
        reasons.append("low_or_missing_stability")

    if (
        not np.isfinite(s_global)
        or s_global < adaptive_s_floor
    ):
        reasons.append("low_or_missing_S_global")

    if (
        np.isfinite(cost)
        and cost > maximum_cost
    ):
        reasons.append("extreme_cost")

    source = int(row["source"])
    target = int(row["target"])

    maximum_membership = max(
        membership_percentile.get(
            source,
            0.0,
        ),
        membership_percentile.get(
            target,
            0.0,
        ),
    )

    if (
        membership_percentile
        and maximum_membership
        < config.min_bridge_membership_percentile
    ):
        reasons.append(
            "low_root_specific_membership"
        )

    reason_column = first_column(
        row.to_frame().T,
        (
            "edge_truth_gate_reasons",
            "edge_truth_gate_reasons_audit",
        ),
    )

    reason_text = (
        str(row[reason_column]).lower()
        if reason_column is not None
        else ""
    )

    hard_tokens = (
        "extreme_cost",
        "forbidden",
        "hard_fail",
        "cross_compartment_conflict",
        "environment_conflict",
    )

    for token in hard_tokens:
        if token in reason_text:
            reasons.append(
                f"hard_rejection:{token}"
            )

    return len(reasons) == 0, reasons


def find_bridge(
    all_edges: pd.DataFrame,
    raw_edges: pd.DataFrame,
    root_pos: int,
    anchors: set[int],
    target_nodes: set[int],
    membership_percentile: dict[int, float],
    config: Config,
) -> tuple[pd.DataFrame, str]:
    if (
        not anchors
        or not target_nodes
        or all_edges.empty
    ):
        return pd.DataFrame(), (
            "missing anchors or target component"
        )

    graph = graph_from_edges(all_edges)

    best_path: Optional[list[int]] = None

    for anchor in sorted(anchors):
        if anchor not in graph:
            continue

        for target in sorted(target_nodes):
            if target not in graph:
                continue

            try:
                path = nx.shortest_path(
                    graph,
                    source=anchor,
                    target=target,
                )
            except (
                nx.NetworkXNoPath,
                nx.NodeNotFound,
            ):
                continue

            number_of_edges = len(path) - 1

            if (
                number_of_edges < 1
                or number_of_edges
                > config.max_bridge_edges
            ):
                continue

            if (
                best_path is None
                or len(path) < len(best_path)
            ):
                best_path = [
                    int(node)
                    for node in path
                ]

    if best_path is None:
        return pd.DataFrame(), (
            "no bridge path within maximum length"
        )

    selected_rows = []
    failures = []

    for source, target in zip(
        best_path[:-1],
        best_path[1:],
    ):
        key = edge_key(source, target)

        subset = all_edges.loc[
            (all_edges["_edge_u"] == key[0])
            & (all_edges["_edge_v"] == key[1])
        ]

        if "root_pos" in subset.columns:
            subset = subset.loc[
                subset["root_pos"] == int(root_pos)
            ]

        if subset.empty:
            failures.append(
                f"missing edge {source}-{target}"
            )
            continue

        row = subset.iloc[0]

        allowed, reasons = bridge_edge_allowed(
            row,
            raw_edges,
            membership_percentile,
            config,
        )

        if not allowed:
            failures.append(
                f"{source}-{target}:"
                + "|".join(reasons)
            )

        selected_rows.append(row)

    if failures:
        return pd.DataFrame(), "; ".join(
            failures
        )

    return (
        pd.DataFrame(
            [
                row.to_dict()
                for row in selected_rows
            ]
        ),
        "|".join(
            str(node)
            for node in best_path
        ),
    )


def make_tree(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()

    graph = nx.Graph()

    for index, row in frame.iterrows():
        cost = metric(
            row,
            (
                "cost_final",
                "edge_cost",
                "base_cost",
            ),
        )

        if not np.isfinite(cost):
            cost = 1.0

        graph.add_edge(
            int(row["source"]),
            int(row["target"]),
            weight=float(cost),
            row_index=index,
        )

    tree = nx.minimum_spanning_tree(
        graph,
        weight="weight",
    )

    selected_indices = [
        data["row_index"]
        for _, _, data
        in tree.edges(data=True)
    ]

    return frame.loc[
        selected_indices
    ].copy()


def ensure_root_metadata(
    frame: pd.DataFrame,
    root_pos: int,
    root_index: int,
    root_name: str,
) -> pd.DataFrame:
    output = frame.copy()

    output["root_pos"] = int(root_pos)
    output["root_index"] = int(root_index)
    output["root_id"] = str(root_name)

    return output


def evaluate_root(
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
    root_pos = int(root_row["root_pos"])
    root_index = int(
        root_row["root_index"]
    )
    root_name = str(
        root_row["root_name"]
    )

    current_root = (
        current_final.loc[
            current_final["root_pos"]
            == root_pos
        ].copy()
        if (
            not current_final.empty
            and "root_pos"
            in current_final.columns
        )
        else pd.DataFrame()
    )

    # v7.4.3.3 已接受结果完全保留。
    if not current_root.empty:
        current_root = ensure_root_metadata(
            current_root,
            root_pos,
            root_index,
            root_name,
        )

        current_root[
            "multiroot_survival_status"
        ] = "PRESERVED_V7_4_3_3"

        return current_root, {
            "root_pos": root_pos,
            "root_index": root_index,
            "root_name": root_name,
            "decision": "KEEP",
            "decision_reason": (
                "preserved accepted v7.4.3.3 root"
            ),
            "pre_edges": np.nan,
            "raw_gate_edges": np.nan,
            "retained_nodes": len(
                node_set(current_root)
            ),
            "retained_edges": len(
                current_root
            ),
            "bridge_edges": 0,
            "truth_level_v7_4_3_4": 1,
            "survival_score": (
                100000.0 + len(current_root)
            ),
            "was_v7_4_3_3_accepted": True,
        }

    validity = root_validity.get(
        root_pos,
        {},
    )

    hard_failure, hard_reason = (
        root_hard_failure(validity)
    )

    if hard_failure:
        return pd.DataFrame(), {
            "root_pos": root_pos,
            "root_index": root_index,
            "root_name": root_name,
            "decision": "REJECT",
            "decision_reason": (
                "root hard failure: "
                + hard_reason
            ),
            "pre_edges": 0,
            "raw_gate_edges": 0,
            "retained_nodes": 0,
            "retained_edges": 0,
            "bridge_edges": 0,
            "truth_level_v7_4_3_4": 0,
            "survival_score": 0.0,
            "was_v7_4_3_3_accepted": False,
        }

    root_pre = (
        pre_edges.loc[
            pre_edges["root_pos"]
            == root_pos
        ].copy()
        if "root_pos" in pre_edges.columns
        else pre_edges.copy()
    )

    root_audit = (
        audit.loc[
            audit["root_pos"]
            == root_pos
        ].copy()
        if (
            not audit.empty
            and "root_pos" in audit.columns
        )
        else audit.copy()
    )

    merged = merge_edge_audit(
        root_pre,
        root_audit,
    )

    if merged.empty:
        return pd.DataFrame(), {
            "root_pos": root_pos,
            "root_index": root_index,
            "root_name": root_name,
            "decision": "REJECT",
            "decision_reason": (
                "no pre-truth candidate tree"
            ),
            "pre_edges": 0,
            "raw_gate_edges": 0,
            "retained_nodes": 0,
            "retained_edges": 0,
            "bridge_edges": 0,
            "truth_level_v7_4_3_4": 0,
            "survival_score": 0.0,
            "was_v7_4_3_3_accepted": False,
        }

    percentiles = membership_percentiles(
        membership,
        root_pos,
    )

    raw_edges = merged.loc[
        merged["_raw_pass"]
    ].copy()

    raw_graph = graph_from_edges(
        raw_edges
    )

    components = (
        [
            set(map(int, component))
            for component
            in nx.connected_components(
                raw_graph
            )
        ]
        if raw_graph.number_of_nodes()
        else []
    )

    anchors = root_anchor_nodes(
        dataset_dir,
        root_pos,
        root_index,
        percentiles,
    )

    candidates = []

    for component in components:
        component_edges = raw_edges.loc[
            raw_edges["source"].isin(
                component
            )
            & raw_edges["target"].isin(
                component
            )
        ].copy()

        component_memberships = [
            percentiles[node]
            for node in component
            if node in percentiles
        ]

        median_percentile = (
            float(
                np.median(
                    component_memberships
                )
            )
            if component_memberships
            else np.nan
        )

        membership_allowed = (
            not percentiles
            or not np.isfinite(
                median_percentile
            )
            or median_percentile
            >= config.min_component_membership_percentile
        )

        size_allowed = (
            len(component)
            >= config.min_component_nodes
            and len(component_edges)
            >= config.min_component_edges
        )

        if (
            size_allowed
            and membership_allowed
        ):
            candidates.append(
                (
                    component,
                    component_edges,
                    median_percentile,
                )
            )

    if not candidates:
        return pd.DataFrame(), {
            "root_pos": root_pos,
            "root_index": root_index,
            "root_name": root_name,
            "decision": "REJECT",
            "decision_reason": (
                "no independently supported "
                "raw-gate component"
            ),
            "pre_edges": len(merged),
            "raw_gate_edges": len(raw_edges),
            "retained_nodes": 0,
            "retained_edges": 0,
            "bridge_edges": 0,
            "truth_level_v7_4_3_4": 0,
            "survival_score": 0.0,
            "was_v7_4_3_3_accepted": False,
        }

    directly_connected = [
        candidate
        for candidate in candidates
        if candidate[0] & anchors
    ]

    candidate_pool = (
        directly_connected
        if directly_connected
        else candidates
    )

    candidate_pool.sort(
        key=lambda item: (
            len(item[1]),
            len(item[0]),
            (
                item[2]
                if np.isfinite(item[2])
                else 0.0
            ),
        ),
        reverse=True,
    )

    (
        selected_nodes,
        selected_raw_edges,
        median_percentile,
    ) = candidate_pool[0]

    bridge = pd.DataFrame()
    bridge_description = ""

    if not (selected_nodes & anchors):
        bridge, bridge_description = (
            find_bridge(
                merged,
                raw_edges,
                root_pos,
                anchors,
                selected_nodes,
                percentiles,
                config,
            )
        )

        if bridge.empty:
            return pd.DataFrame(), {
                "root_pos": root_pos,
                "root_index": root_index,
                "root_name": root_name,
                "decision": "REJECT",
                "decision_reason": (
                    "root attachment rejected: "
                    + bridge_description
                ),
                "pre_edges": len(merged),
                "raw_gate_edges": len(
                    raw_edges
                ),
                "retained_nodes": 0,
                "retained_edges": 0,
                "bridge_edges": 0,
                "truth_level_v7_4_3_4": 0,
                "survival_score": 0.0,
                "was_v7_4_3_3_accepted": False,
            }

    retained = pd.concat(
        [
            selected_raw_edges,
            bridge,
        ],
        ignore_index=True,
        sort=False,
    ).drop_duplicates(
        [
            "_edge_u",
            "_edge_v",
        ]
    )

    retained = make_tree(retained)

    raw_fraction = (
        len(selected_raw_edges)
        / max(len(merged), 1)
    )

    retained_nodes = node_set(retained)

    structurally_supported = (
        len(retained_nodes)
        >= config.min_component_nodes
        and len(retained)
        >= config.min_component_edges
        and raw_fraction
        >= config.min_raw_pass_fraction
    )

    if not structurally_supported:
        return pd.DataFrame(), {
            "root_pos": root_pos,
            "root_index": root_index,
            "root_name": root_name,
            "decision": "REJECT",
            "decision_reason": (
                "insufficient independent support: "
                f"nodes={len(retained_nodes)}, "
                f"edges={len(retained)}, "
                f"raw_fraction={raw_fraction:.3f}"
            ),
            "pre_edges": len(merged),
            "raw_gate_edges": len(
                raw_edges
            ),
            "retained_nodes": len(
                retained_nodes
            ),
            "retained_edges": len(
                retained
            ),
            "bridge_edges": len(bridge),
            "truth_level_v7_4_3_4": 0,
            "survival_score": 0.0,
            "was_v7_4_3_3_accepted": False,
        }

    retained = ensure_root_metadata(
        retained,
        root_pos,
        root_index,
        root_name,
    )

    bridge_keys = edge_set(bridge)

    retained[
        "multiroot_survival_bridge"
    ] = [
        edge_key(source, target)
        in bridge_keys
        for source, target in zip(
            retained["source"],
            retained["target"],
        )
    ]

    retained[
        "multiroot_survival_status"
    ] = [
        (
            "ACCEPTED_ROOT_BRIDGE"
            if is_bridge
            else "ACCEPTED_RAW_GATE_COMPONENT"
        )
        for is_bridge in retained[
            "multiroot_survival_bridge"
        ]
    ]

    retained[
        "multiroot_survival_method"
    ] = METHOD

    confidence_column = first_column(
        selected_raw_edges,
        ("edge_confidence",),
    )

    confidence_median = (
        float(
            pd.to_numeric(
                selected_raw_edges[
                    confidence_column
                ],
                errors="coerce",
            ).median()
        )
        if confidence_column is not None
        else 0.0
    )

    survival_score = (
        len(selected_raw_edges)
        + 0.25 * len(selected_nodes)
        + 5.0 * (
            confidence_median
            if np.isfinite(
                confidence_median
            )
            else 0.0
        )
        - len(bridge)
    )

    return retained, {
        "root_pos": root_pos,
        "root_index": root_index,
        "root_name": root_name,
        "decision": "KEEP",
        "decision_reason": (
            "independent raw-gate component"
            + (
                f"; bridge={bridge_description}"
                if len(bridge)
                else ""
            )
        ),
        "pre_edges": len(merged),
        "raw_gate_edges": len(
            raw_edges
        ),
        "retained_nodes": len(
            retained_nodes
        ),
        "retained_edges": len(
            retained
        ),
        "bridge_edges": len(bridge),
        "root_membership_percentile_median": (
            median_percentile
        ),
        "truth_level_v7_4_3_4": 1,
        "survival_score": survival_score,
        "was_v7_4_3_3_accepted": False,
    }


def deduplicate_trees(
    trees: dict[int, pd.DataFrame],
    summaries: dict[int, dict[str, Any]],
    config: Config,
) -> tuple[
    dict[int, pd.DataFrame],
    pd.DataFrame,
]:
    kept: dict[int, pd.DataFrame] = {}
    audit_rows = []

    ordered_roots = sorted(
        trees,
        key=lambda root_pos: (
            summaries[root_pos].get(
                "was_v7_4_3_3_accepted",
                False,
            ),
            to_number(
                summaries[root_pos].get(
                    "survival_score",
                    0.0,
                ),
                0.0,
            ),
        ),
        reverse=True,
    )

    for root_pos in ordered_roots:
        candidate = trees[root_pos]

        candidate_nodes = node_set(
            candidate
        )
        candidate_edges = edge_set(
            candidate
        )

        duplicate_of = None
        duplicate_node_jaccard = 0.0
        duplicate_edge_jaccard = 0.0

        for kept_root, kept_tree in kept.items():
            node_similarity = jaccard(
                candidate_nodes,
                node_set(kept_tree),
            )

            edge_similarity = jaccard(
                candidate_edges,
                edge_set(kept_tree),
            )

            if (
                node_similarity
                >= config.duplicate_node_jaccard
                and edge_similarity
                >= config.duplicate_edge_jaccard
            ):
                duplicate_of = kept_root
                duplicate_node_jaccard = (
                    node_similarity
                )
                duplicate_edge_jaccard = (
                    edge_similarity
                )
                break

        if duplicate_of is None:
            kept[root_pos] = candidate

            audit_rows.append(
                {
                    "root_pos": root_pos,
                    "decision": (
                        "KEEP_DISTINCT"
                    ),
                    "duplicate_of_root_pos": "",
                    "node_jaccard": np.nan,
                    "edge_jaccard": np.nan,
                }
            )

        else:
            summaries[root_pos][
                "decision"
            ] = "REJECT"

            summaries[root_pos][
                "decision_reason"
            ] = (
                "post-tree duplicate of "
                f"root_pos={duplicate_of}; "
                "node_jaccard="
                f"{duplicate_node_jaccard:.3f}; "
                "edge_jaccard="
                f"{duplicate_edge_jaccard:.3f}"
            )

            summaries[root_pos][
                "retained_nodes"
            ] = 0

            summaries[root_pos][
                "retained_edges"
            ] = 0

            summaries[root_pos][
                "truth_level_v7_4_3_4"
            ] = 0

            audit_rows.append(
                {
                    "root_pos": root_pos,
                    "decision": (
                        "REJECT_DUPLICATE_AFTER_TREE"
                    ),
                    "duplicate_of_root_pos": (
                        duplicate_of
                    ),
                    "node_jaccard": (
                        duplicate_node_jaccard
                    ),
                    "edge_jaccard": (
                        duplicate_edge_jaccard
                    ),
                }
            )

    return kept, pd.DataFrame(
        audit_rows
    )


def remove_internal_columns(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    if frame.empty:
        return frame

    return frame.drop(
        columns=[
            column
            for column in frame.columns
            if column.startswith("_")
        ],
        errors="ignore",
    )


def process_dataset(
    source_dir: Path,
    output_dir: Path,
    config: Config,
) -> dict[str, Any]:
    if not source_dir.is_dir():
        raise FileNotFoundError(
            f"Missing dataset directory: "
            f"{source_dir}"
        )

    if output_dir.exists():
        shutil.rmtree(output_dir)

    shutil.copytree(
        source_dir,
        output_dir,
    )

    pre_edges, pre_source = (
        load_pre_truth_edges(
            source_dir
        )
    )

    audit = read_csv(
        source_dir
        / "edge_truth_gate_audit.csv"
    )

    audit = (
        prepare_edges(audit)
        if not audit.empty
        else audit
    )

    current_final = read_csv(
        source_dir
        / "final_selected_backbone_tree_edges.csv"
    )

    current_final = (
        prepare_edges(current_final)
        if not current_final.empty
        else current_final
    )

    membership, membership_source = (
        load_membership(source_dir)
    )

    roots = load_roots(
        source_dir,
        pre_edges,
        membership,
    )

    if roots.empty:
        raise ValueError(
            "No candidate roots resolved."
        )

    validity = load_root_validity(
        source_dir
    )

    trees: dict[int, pd.DataFrame] = {}
    summaries: dict[int, dict[str, Any]] = {}

    for row in roots.itertuples(
        index=False
    ):
        root_row = pd.Series(
            row._asdict()
        )

        tree, summary = evaluate_root(
            source_dir,
            root_row,
            pre_edges,
            audit,
            current_final,
            membership,
            validity,
            config,
        )

        root_pos = int(
            summary["root_pos"]
        )

        summaries[root_pos] = summary

        if (
            summary["decision"] == "KEEP"
            and not tree.empty
        ):
            trees[root_pos] = tree

    trees, duplicate_audit = (
        deduplicate_trees(
            trees,
            summaries,
            config,
        )
    )

    final_parts = [
        trees[root_pos]
        for root_pos in sorted(trees)
    ]

    final_edges = (
        pd.concat(
            final_parts,
            ignore_index=True,
            sort=False,
        )
        if final_parts
        else pd.DataFrame()
    )

    final_edges = remove_internal_columns(
        final_edges
    )

    old_final_path = (
        source_dir
        / "final_selected_backbone_tree_edges.csv"
    )

    if old_final_path.exists():
        shutil.copy2(
            old_final_path,
            output_dir
            / (
                "v7_4_3_3_original_"
                "final_selected_backbone_"
                "tree_edges.csv"
            ),
        )

    write_csv(
        final_edges,
        output_dir
        / "final_selected_backbone_tree_edges.csv",
    )

    write_csv(
        final_edges,
        output_dir
        / "root_specific_tree_edges.csv",
    )

    write_csv(
        final_edges,
        output_dir
        / "refined_root_specific_tree_edges.csv",
    )

    summary_table = pd.DataFrame(
        [
            summaries[root_pos]
            for root_pos
            in sorted(summaries)
        ]
    )

    write_csv(
        summary_table,
        output_dir
        / "multiroot_survival_by_root.csv",
    )

    write_csv(
        duplicate_audit,
        output_dir
        / "multiroot_dedup_audit.csv",
    )

    original_root_count = (
        int(
            current_final[
                "root_pos"
            ].nunique()
        )
        if (
            not current_final.empty
            and "root_pos"
            in current_final.columns
        )
        else 0
    )

    final_root_count = (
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

    summary = {
        "method": METHOD,
        "dataset": source_dir.name,
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "candidate_root_count": len(roots),
        "v7_4_3_3_final_root_count": (
            original_root_count
        ),
        "v7_4_3_4_final_root_count": (
            final_root_count
        ),
        "new_independently_retained_root_count": (
            max(
                final_root_count
                - original_root_count,
                0,
            )
        ),
        "final_node_count": len(
            node_set(final_edges)
        ),
        "final_edge_count": len(
            final_edges
        ),
        "pre_edge_source": pre_source,
        "membership_source": (
            membership_source
        ),
        "kept_roots": (
            summary_table.loc[
                summary_table["decision"]
                == "KEEP",
                "root_name",
            ].astype(str).tolist()
        ),
        "config": asdict(config),
        "scientific_status": (
            "Newly retained roots are "
            "structurally plausible "
            "root-conditioned candidates "
            "at Truth Level 1 at most."
        ),
    }

    (
        output_dir
        / "multiroot_survival_run_summary.json"
    ).write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return summary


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
            "tme_v7_4_3_4_"
            "multiroot_survival_all7"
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

    rows = []
    failures = []

    for dataset in args.datasets:
        print(
            f"[START] {dataset}",
            flush=True,
        )

        try:
            summary = process_dataset(
                source_root / dataset,
                output_root / dataset,
                config,
            )

            rows.append(summary)

            print(
                f"[PASS] {dataset}: "
                f"roots "
                f"{summary['v7_4_3_3_final_root_count']}"
                f" -> "
                f"{summary['v7_4_3_4_final_root_count']}; "
                f"new="
                f"{summary['new_independently_retained_root_count']}; "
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
                            limit=12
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

    master = pd.DataFrame(rows)

    if not master.empty:
        write_csv(
            master,
            output_root
            / "MASTER_MULTIROOT_SURVIVAL_QC.csv",
        )

    if failures:
        write_csv(
            pd.DataFrame(failures),
            output_root
            / "MULTIROOT_SURVIVAL_FAILURES.csv",
        )

    report = [
        "# NicheForest v7.4.3.4 "
        "multi-root survival",
        "",
        "| Dataset | v7.4.3.3 roots | "
        "v7.4.3.4 roots | New roots | "
        "Nodes | Edges |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for row in rows:
        report.append(
            f"| {row['dataset']} | "
            f"{row['v7_4_3_3_final_root_count']} | "
            f"{row['v7_4_3_4_final_root_count']} | "
            f"{row['new_independently_retained_root_count']} | "
            f"{row['final_node_count']} | "
            f"{row['final_edge_count']} |"
        )

    if failures:
        report.extend(
            [
                "",
                "## Failures",
                "",
            ]
        )

        for failure in failures:
            report.append(
                f"- {failure['dataset']}: "
                f"{failure['error_type']}: "
                f"{failure['error']}"
            )

    (
        output_root
        / "MULTIROOT_SURVIVAL_REPORT.md"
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
            f"({len(rows)}/"
            f"{len(args.datasets)})"
        )
        return 1

    print(
        f"[FINAL] PASS "
        f"({len(rows)}/"
        f"{len(args.datasets)})"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())