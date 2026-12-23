#!/usr/bin/env python
"""Attribute v7.4.7.0 candidate MST changes to legacy relation modifiers."""

from __future__ import annotations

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


def canonical_edges(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    source = pd.to_numeric(out["source"], errors="raise").astype(int)
    target = pd.to_numeric(out["target"], errors="raise").astype(int)
    out["edge_u"] = np.minimum(source, target)
    out["edge_v"] = np.maximum(source, target)
    return out


def main() -> int:
    project = Path(__file__).resolve().parents[2]
    bundle = project / "NicheForest_v7_4_6_all7_reproduction_bundle"
    candidate = (
        project / "outputs" / "v7_4_7_0_all7_relation_aware_candidate_complete"
    )
    attribution_frames = []
    selected_frames = []
    for dataset in DATASETS:
        tree_dir = candidate / "trees" / dataset
        relation = canonical_edges(pd.read_csv(tree_dir / "EDGE_RELATION_SCORES.csv"))
        new = canonical_edges(pd.read_csv(tree_dir / "COMPONENT_MST_EDGES.csv"))
        old = canonical_edges(
            pd.read_csv(
                bundle
                / "reproduced_results_test"
                / dataset
                / "COMPONENT_MST_EDGES.csv"
            )
        )
        relation["dataset"] = dataset
        new["dataset"] = dataset
        old["dataset"] = dataset
        keys = ["dataset", "root_cluster", "edge_u", "edge_v"]
        new_keys = new[keys].drop_duplicates().assign(in_candidate=True)
        old_keys = old[keys].drop_duplicates().assign(in_frozen=True)
        union = old_keys.merge(new_keys, on=keys, how="outer")
        union["in_frozen"] = union["in_frozen"].eq(True)
        union["in_candidate"] = union["in_candidate"].eq(True)
        union["edge_action"] = np.select(
            [
                union["in_frozen"] & union["in_candidate"],
                (~union["in_frozen"]) & union["in_candidate"],
                union["in_frozen"] & (~union["in_candidate"]),
            ],
            ["kept", "added", "removed"],
            default="invalid",
        )
        union = union.merge(
            relation,
            on=keys,
            how="left",
            validate="one_to_one",
            suffixes=("", "_relation"),
        )
        attribution_frames.append(union)
        selected_frames.append(
            union.loc[union["in_candidate"]].copy()
        )

    attribution = pd.concat(attribution_frames, ignore_index=True)
    selected = pd.concat(selected_frames, ignore_index=True)
    attribution.to_csv(
        candidate / "ALL7_EDGE_CHANGE_RELATION_ATTRIBUTION.csv.gz",
        index=False,
        encoding="utf-8-sig",
        compression="gzip",
    )
    summary = (
        selected.groupby(["dataset", "root_cluster"], as_index=False)
        .agg(
            candidate_mst_edges=("edge_action", "size"),
            kept_edges=("edge_action", lambda x: int((x == "kept").sum())),
            added_edges=("edge_action", lambda x: int((x == "added").sum())),
            high_confidence_relation_edges=(
                "high_confidence_relation",
                lambda x: int(pd.Series(x).astype(str).str.lower().eq("true").sum()),
            ),
            promotion_dominant_edges=(
                "dominant_relation_modifier",
                lambda x: int((x == "promotion").sum()),
            ),
            promotion_nonzero_edges=(
                "promotion",
                lambda x: int((pd.to_numeric(x, errors="coerce") > 0).sum()),
            ),
            inhibition_dominant_edges=(
                "dominant_relation_modifier",
                lambda x: int((x == "inhibition").sum()),
            ),
            inhibition_nonzero_edges=(
                "inhibition",
                lambda x: int((pd.to_numeric(x, errors="coerce") > 0).sum()),
            ),
            collision_conflict_dominant_edges=(
                "dominant_relation_modifier",
                lambda x: int((x == "collision_conflict").sum()),
            ),
            collision_conflict_nonzero_edges=(
                "collision_conflict",
                lambda x: int((pd.to_numeric(x, errors="coerce") > 0).sum()),
            ),
            collision_merge_dominant_edges=(
                "dominant_relation_modifier",
                lambda x: int((x == "collision_merge").sum()),
            ),
            collision_merge_nonzero_edges=(
                "collision_merge",
                lambda x: int((pd.to_numeric(x, errors="coerce") > 0).sum()),
            ),
            collision_boundary_dominant_edges=(
                "dominant_relation_modifier",
                lambda x: int((x == "collision_boundary").sum()),
            ),
            collision_boundary_nonzero_edges=(
                "collision_boundary",
                lambda x: int((pd.to_numeric(x, errors="coerce") > 0).sum()),
            ),
            median_relation_modifier=("relation_modifier", "median"),
            maximum_relation_modifier=("relation_modifier", "max"),
            minimum_relation_modifier=("relation_modifier", "min"),
        )
    )
    removed = (
        attribution.loc[attribution["edge_action"] == "removed"]
        .groupby(["dataset", "root_cluster"], as_index=False)
        .size()
        .rename(columns={"size": "removed_edges"})
    )
    summary = summary.merge(
        removed, on=["dataset", "root_cluster"], how="left", validate="one_to_one"
    )
    summary["removed_edges"] = summary["removed_edges"].fillna(0).astype(int)
    summary.to_csv(
        candidate / "ALL7_RELATION_USAGE_SUMMARY.csv",
        index=False,
        encoding="utf-8-sig",
    )

    global_counts = {
        "candidate_mst_edges": int(summary["candidate_mst_edges"].sum()),
        "added_edges": int(summary["added_edges"].sum()),
        "removed_edges": int(summary["removed_edges"].sum()),
        "high_confidence_relation_edges": int(
            summary["high_confidence_relation_edges"].sum()
        ),
        "promotion_dominant_edges": int(summary["promotion_dominant_edges"].sum()),
        "promotion_nonzero_edges": int(summary["promotion_nonzero_edges"].sum()),
        "inhibition_dominant_edges": int(summary["inhibition_dominant_edges"].sum()),
        "inhibition_nonzero_edges": int(summary["inhibition_nonzero_edges"].sum()),
        "collision_conflict_dominant_edges": int(
            summary["collision_conflict_dominant_edges"].sum()
        ),
        "collision_conflict_nonzero_edges": int(
            summary["collision_conflict_nonzero_edges"].sum()
        ),
        "collision_merge_dominant_edges": int(
            summary["collision_merge_dominant_edges"].sum()
        ),
        "collision_merge_nonzero_edges": int(
            summary["collision_merge_nonzero_edges"].sum()
        ),
        "collision_boundary_dominant_edges": int(
            summary["collision_boundary_dominant_edges"].sum()
        ),
        "collision_boundary_nonzero_edges": int(
            summary["collision_boundary_nonzero_edges"].sum()
        ),
    }
    lines = [
        "# v7.4.7.0 relation 使用与改边归因",
        "",
        f"- Candidate MST edges: {global_counts['candidate_mst_edges']}",
        f"- Added vs frozen: {global_counts['added_edges']}",
        f"- Removed vs frozen: {global_counts['removed_edges']}",
        f"- High-confidence relation-modified selected edges: {global_counts['high_confidence_relation_edges']}",
        f"- Promotion-dominant selected edges: {global_counts['promotion_dominant_edges']}",
        f"- Promotion-nonzero selected edges: {global_counts['promotion_nonzero_edges']}",
        f"- Inhibition-dominant selected edges: {global_counts['inhibition_dominant_edges']}",
        f"- Inhibition-nonzero selected edges: {global_counts['inhibition_nonzero_edges']}",
        f"- Collision/conflict-dominant selected edges: {global_counts['collision_conflict_dominant_edges']}",
        f"- Collision/conflict-nonzero selected edges: {global_counts['collision_conflict_nonzero_edges']}",
        f"- Collision/merge-dominant selected edges: {global_counts['collision_merge_dominant_edges']}",
        f"- Collision/merge-nonzero selected edges: {global_counts['collision_merge_nonzero_edges']}",
        f"- Collision-boundary-dominant selected edges: {global_counts['collision_boundary_dominant_edges']}",
        f"- Collision-boundary-nonzero selected edges: {global_counts['collision_boundary_nonzero_edges']}",
        "",
        "注意：旧版默认 `lambda_collision_boundary=0`，所以纯 shared-boundary collision 不直接改变代价；collision 通过 conflict/merge 分支影响选边。",
        "",
    ]
    (candidate / "RELATION_USAGE_REPORT.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(global_counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
