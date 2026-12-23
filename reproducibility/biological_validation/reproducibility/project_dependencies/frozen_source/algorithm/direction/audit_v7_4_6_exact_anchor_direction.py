#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent invariant audit for the v7.4.6 direction-only layer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.direction_root.resolve()

    nodes = pd.read_csv(root / "ALL7_NODE_PSEUDOTIME.csv")
    edges = pd.read_csv(root / "ALL7_DIRECTED_COMPONENT_MST_EDGES.csv")
    summary = pd.read_csv(root / "ALL7_COMPONENT_DIRECTION_SUMMARY.csv")
    status = json.loads((root / "RUN_STATUS.json").read_text(encoding="utf-8"))
    failures = pd.read_csv(root / "DIRECTION_FAILURES.csv")

    problems: list[str] = []
    if len(failures):
        problems.append(f"direction failures={len(failures)}")
    if edges.duplicated(
        ["dataset", "root_cluster", "component_id", "component_hash", "node_u", "node_v"]
    ).any():
        problems.append("duplicate formal edges")
    if not edges.topology_edge_preserved.astype(bool).all():
        problems.append("topology_edge_preserved contains false")
    if not summary.topology_unchanged.astype(bool).all():
        problems.append("component topology_unchanged contains false")
    if not (
        summary.input_edge_hash.astype(str)
        == summary.output_undirected_edge_hash.astype(str)
    ).all():
        problems.append("input/output undirected edge hash mismatch")
    if not summary.formal_mst_invariant.astype(bool).all():
        problems.append("formal MST invariant failure")
    if not summary.all_exact_anchors_fixed_to_zero.astype(bool).all():
        problems.append("component anchor-zero summary failure")

    anchors = nodes[nodes.is_exact_anchor.astype(bool)]
    if not np.allclose(
        pd.to_numeric(anchors.constrained_pseudotime, errors="coerce"),
        0.0,
        atol=0.0,
        rtol=0.0,
    ):
        problems.append("one or more exact anchors have nonzero pseudotime")

    directed = edges[edges.direction_status == "exact_anchor_outward"].copy()
    unresolved = edges[edges.direction_status != "exact_anchor_outward"].copy()
    if directed[["oriented_source", "oriented_target"]].isna().any().any():
        problems.append("directed edge has missing oriented endpoint")
    if unresolved[["oriented_source", "oriented_target"]].notna().any().any():
        problems.append("unresolved edge has a forced oriented endpoint")

    source_tau = np.where(
        directed.oriented_source.astype(int) == directed.node_u.astype(int),
        directed.node_u_pseudotime.astype(float),
        directed.node_v_pseudotime.astype(float),
    )
    target_tau = np.where(
        directed.oriented_target.astype(int) == directed.node_v.astype(int),
        directed.node_v_pseudotime.astype(float),
        directed.node_u_pseudotime.astype(float),
    )
    if not np.all(target_tau > source_tau):
        problems.append("a directed edge is not strictly increasing in pseudotime")

    if int(summary.n_edges.sum()) != len(edges):
        problems.append("summary/formal edge total mismatch")
    if int(summary.n_direction_inferred.sum()) != len(directed):
        problems.append("summary/directed edge total mismatch")
    if int(summary.n_direction_not_inferred.sum()) != len(unresolved):
        problems.append("summary/unresolved edge total mismatch")

    hashes = sorted(summary.direction_config_hash.astype(str).unique())
    if hashes != [str(status["direction_config_hash"])]:
        problems.append("direction config hash mismatch")

    audit = {
        "status": "PASS" if not problems else "FAIL",
        "direction_config_hash": str(status["direction_config_hash"]),
        "n_datasets": int(nodes.dataset.nunique()),
        "n_roots": int(
            nodes[["dataset", "root_cluster"]].drop_duplicates().shape[0]
        ),
        "n_components": int(len(summary)),
        "n_nodes_by_root_component": int(len(nodes)),
        "n_formal_edges": int(len(edges)),
        "n_direction_inferred": int(len(directed)),
        "n_direction_not_inferred": int(len(unresolved)),
        "direction_inferred_fraction": float(len(directed) / len(edges)),
        "n_exact_anchor_nodes_by_component": int(len(anchors)),
        "all_exact_anchors_zero": not any(
            "nonzero pseudotime" in problem for problem in problems
        ),
        "all_directed_edges_strictly_increasing": not any(
            "strictly increasing" in problem for problem in problems
        ),
        "all_topologies_unchanged": not any(
            "topology" in problem or "edge hash" in problem for problem in problems
        ),
        "truth_or_time_used": False,
        "historical_proxy_used": False,
        "problems": problems,
    }
    (root / "INDEPENDENT_DIRECTION_AUDIT.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if problems:
        print("[FINAL] DIRECTION_AUDIT_FAIL")
        return 2
    print("[FINAL] DIRECTION_AUDIT_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
