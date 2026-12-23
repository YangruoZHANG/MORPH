#!/usr/bin/env python3
"""Unit tests for exact cluster-to-metacell anchors (no single-cell root lookup)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


def load_entry():
    path = Path(__file__).resolve().parents[1] / "run_tme_v7_4_4_4_gse_exact_cluster_to_metacell_mapping.py"
    spec = importlib.util.spec_from_file_location("v7444_entry", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def main() -> None:
    entry = load_entry()
    clusters = pd.DataFrame({"cell": ["a", "b", "c", "d", "e"], "cluster": ["C08", "C08", "C08", "C48", "C48"]})
    metacells = pd.DataFrame({"cell_name": ["a", "b", "c", "d", "e"], "metacell_id": ["MC2", "MC1", "MC2", "MC1", "MC3"], "metacell_index": [2, 1, 2, 1, 3]})
    anchors, _ = entry.build_weighted_cluster_anchors(clusters, metacells, ["C08", "C48"])
    assert set(anchors.cluster) == {"C08", "C48"}
    assert anchors.groupby("cluster").normalized_anchor_weight.sum().eq(1.0).all()
    assert len(anchors) == 4  # every non-zero Cxx/metacell membership is retained
    assert set(anchors.loc[anchors.cluster.eq("C08"), "metacell_id"]) == {"MC1", "MC2"}
    # Row order cannot affect anchor membership or deterministic rank.
    shuffled, _ = entry.build_weighted_cluster_anchors(clusters.sample(frac=1, random_state=3), metacells.sample(frac=1, random_state=4), ["C08", "C48"])
    cols = ["cluster", "metacell_id", "n_cells_C_and_M", "normalized_anchor_weight", "anchor_rank_by_weight"]
    assert anchors[cols].sort_values(cols[:2]).reset_index(drop=True).equals(shuffled[cols].sort_values(cols[:2]).reset_index(drop=True))
    duplicate = pd.concat([clusters, clusters.iloc[[0]]], ignore_index=True)
    try:
        entry.build_weighted_cluster_anchors(duplicate, metacells, ["C08"])
    except ValueError as exc:
        assert "duplicate canonical cell ID" in str(exc)
    else:
        raise AssertionError("duplicate cell IDs must block exact mapping")
    print("[PASS] Cxx roots are treated as cluster-level weighted anchor sets")
    print("[PASS] all non-zero memberships are retained without projection/top-k/cutoff")


if __name__ == "__main__":
    main()
