#!/usr/bin/env python
"""Build a read-only visualization adapter for the formal v7.4.7 forest.

The historical CB plotting programs expect one ``final-root`` containing
``metacell_inputs``, ``metacells`` and ``trees_v6_cmi_e``.  This script maps
the formally adopted v7.4.7 tables into that interface without recomputing or
changing roots, Markov membership, candidate edges, components, MST edges,
direction, or pseudotime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import anndata as ad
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
EPS = np.finfo(float).eps


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def link_or_copy(source: Path, target: Path, *, allow_large_copy: bool = False) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return "existing"
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        if source.stat().st_size > 64 * 1024 * 1024 and not allow_large_copy:
            return "skipped_large_copy"
        shutil.copy2(source, target)
        return "copy"


def bool_series(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def entropy_rows(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    clipped = np.clip(matrix, EPS, 1.0)
    raw = -(clipped * np.log(clipped)).sum(axis=1)
    norm = raw / max(np.log(matrix.shape[1]), EPS)
    return raw, norm


def representative_anchors(anchors: pd.DataFrame, nodes: pd.DataFrame) -> pd.DataFrame:
    lookup = dict(zip(nodes["node_name"].astype(str), nodes["node_id"].astype(int)))
    ordered = anchors.sort_values(
        ["root_cluster", "cluster_mass_weight", "anchor_metacell"],
        ascending=[True, False, True],
        kind="stable",
    )
    reps = ordered.drop_duplicates("root_cluster").copy()
    reps["root_index"] = reps["anchor_metacell"].astype(str).map(lookup)
    if reps["root_index"].isna().any():
        missing = reps.loc[reps["root_index"].isna(), "anchor_metacell"].tolist()
        raise ValueError(f"Anchor metacells absent from node universe: {missing[:8]}")
    reps["root_index"] = reps["root_index"].astype(int)
    return reps


def build_soft_tables(
    dataset: str,
    roots: list[str],
    root_indices: dict[str, int],
    nodes: pd.DataFrame,
    a_sharp: pd.DataFrame,
    theta: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    matrix = a_sharp[[f"A_sharp_{root}" for root in roots]].to_numpy(float)
    matrix = np.clip(matrix, 0.0, None)
    row_sums = matrix.sum(axis=1, keepdims=True)
    matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > EPS)
    primary = np.argmax(matrix, axis=1)
    order = np.argsort(-matrix, axis=1, kind="stable")
    secondary = order[:, 1] if len(roots) > 1 else primary.copy()
    raw_entropy, norm_entropy = entropy_rows(matrix)
    active = (matrix >= theta).sum(axis=1)

    long_rows: list[dict[str, object]] = []
    for node_id, node_name in nodes[["node_id", "node_name"]].itertuples(index=False, name=None):
        i = int(node_id)
        for root_pos, root in enumerate(roots):
            value = float(matrix[i, root_pos])
            long_rows.append(
                {
                    "node_id": i,
                    "node_name": str(node_name),
                    "root_pos": root_pos,
                    "root_index": int(root_indices[root]),
                    "root_id": root,
                    "A_ik": value,
                    "primary_root": int(primary[i]),
                    "primary_root_id": roots[int(primary[i])],
                    "is_primary": root_pos == int(primary[i]),
                    "is_secondary": root_pos == int(secondary[i]),
                    "entropy": float(norm_entropy[i]),
                    "n_active_roots": int(active[i]),
                    "shared_status": "shared" if int(active[i]) > 1 else "single_root",
                }
            )
    long = pd.DataFrame(long_rows)

    diag_rows: list[dict[str, object]] = []
    for i, node_name in nodes[["node_id", "node_name"]].itertuples(index=False, name=None):
        i = int(i)
        p = int(primary[i])
        s = int(secondary[i])
        significant = np.flatnonzero(matrix[i] >= theta).astype(int).tolist()
        diag_rows.append(
            {
                "node_id": i,
                "node_name": str(node_name),
                "primary_root": p,
                "primary_root_index": int(root_indices[roots[p]]),
                "primary_root_name": roots[p],
                "primary_membership": float(matrix[i, p]),
                "secondary_root": s,
                "secondary_root_index": int(root_indices[roots[s]]),
                "secondary_root_name": roots[s],
                "secondary_membership": float(matrix[i, s]),
                "membership_margin": float(matrix[i, p] - matrix[i, s]),
                "root_entropy": float(raw_entropy[i]),
                "root_entropy_norm": float(norm_entropy[i]),
                "shared_score": float(1.0 - (matrix[i, p] - matrix[i, s])),
                "n_significant_roots": len(significant),
                "significant_roots": "|".join(f"T{x}" for x in significant),
                "soft_memberships": "|".join(
                    f"T{k}:{matrix[i, k]:.8g}" for k in range(len(roots))
                ),
                "is_multi_root": len(significant) > 1,
                "multi_root_label": (
                    "high_entropy_multi_root"
                    if len(significant) > 1 and norm_entropy[i] >= 0.65
                    else ("multi_root" if len(significant) > 1 else "single_root")
                ),
            }
        )
    diagnostics = pd.DataFrame(diag_rows)
    summary = (
        diagnostics.groupby("primary_root", as_index=False)
        .agg(
            n_nodes=("node_id", "size"),
            mean_primary_membership=("primary_membership", "mean"),
            mean_entropy=("root_entropy_norm", "mean"),
            n_multi_root=("is_multi_root", "sum"),
        )
    )
    summary["root_id"] = summary["primary_root"].map(dict(enumerate(roots)))
    return long, diagnostics, summary


def standardize_candidate(candidate: pd.DataFrame) -> pd.DataFrame:
    out = candidate.copy()
    out["source"] = pd.to_numeric(out["source"], errors="raise").astype(int)
    out["target"] = pd.to_numeric(out["target"], errors="raise").astype(int)
    if "trajectory_edge_eligible" in out.columns:
        out["trajectory_edge_eligible"] = bool_series(out["trajectory_edge_eligible"])
    else:
        out["trajectory_edge_eligible"] = True
    if "d_global" not in out.columns:
        score = pd.to_numeric(out.get("S_global", 1.0), errors="coerce").fillna(1.0)
        out["d_global"] = 1.0 / np.maximum(score, EPS)
    return out


def formal_tree_edges(
    dataset: str,
    roots: list[str],
    root_indices: dict[str, int],
    nodes: pd.DataFrame,
    mst: pd.DataFrame,
    directed: pd.DataFrame,
    pseudotime: pd.DataFrame,
    candidate: pd.DataFrame,
) -> pd.DataFrame:
    name_by_id = dict(zip(nodes["node_id"].astype(int), nodes["node_name"].astype(str)))
    pos_by_root = {root: pos for pos, root in enumerate(roots)}
    edge_meta = candidate.copy()
    edge_meta["edge_a"] = np.minimum(edge_meta["source"], edge_meta["target"])
    edge_meta["edge_b"] = np.maximum(edge_meta["source"], edge_meta["target"])
    edge_meta = edge_meta.sort_values(["edge_a", "edge_b"], kind="stable").drop_duplicates(
        ["edge_a", "edge_b"]
    )
    edge_lookup = edge_meta.set_index(["edge_a", "edge_b"]).to_dict("index")

    pt_lookup = {
        (str(row.root_cluster), int(row.component_id), int(row.node_id)): float(
            row.constrained_pseudotime
        )
        for row in pseudotime.itertuples(index=False)
    }
    direction_lookup: dict[tuple[str, int, int, int], dict[str, object]] = {}
    for row in directed.itertuples(index=False):
        a, b = sorted([int(row.node_u), int(row.node_v)])
        direction_lookup[(str(row.root_cluster), int(row.component_id), a, b)] = {
            "oriented_source": row.oriented_source,
            "oriented_target": row.oriented_target,
            "direction_status": row.direction_status,
        }

    rows: list[dict[str, object]] = []
    for row in mst.itertuples(index=False):
        root = str(row.root_cluster)
        source, target = int(row.source), int(row.target)
        a, b = sorted([source, target])
        extra = edge_lookup.get((a, b), {})
        direct = direction_lookup.get((root, int(row.component_id), a, b), {})
        oriented_source = pd.to_numeric(
            pd.Series([direct.get("oriented_source")]), errors="coerce"
        ).iloc[0]
        oriented_target = pd.to_numeric(
            pd.Series([direct.get("oriented_target")]), errors="coerce"
        ).iloc[0]
        if pd.notna(oriented_source) and pd.notna(oriented_target):
            osrc, otgt = int(oriented_source), int(oriented_target)
            plot_source, plot_target = osrc, otgt
            direction = "source_to_target"
        else:
            osrc, otgt = source, target
            plot_source, plot_target = source, target
            direction = "not_inferred"
        base = {
            "root_id": root,
            "root_pos": int(pos_by_root[root]),
            "root_index": int(root_indices[root]),
            "source": plot_source,
            "target": plot_target,
            "source_name": name_by_id[plot_source],
            "target_name": name_by_id[plot_target],
            "component_id": int(row.component_id),
            "component_hash": str(row.component_hash),
            "cost_base": float(extra.get("d_global", row.edge_cost)),
            "base_cost": float(extra.get("d_global", row.edge_cost)),
            "cost_final": float(row.edge_cost),
            "edge_cost": float(row.edge_cost),
            "S_global": float(extra.get("S_global", np.nan)),
            "pseudotime_source": pt_lookup.get(
                (root, int(row.component_id), plot_source), np.nan
            ),
            "pseudotime_target": pt_lookup.get(
                (root, int(row.component_id), plot_target), np.nan
            ),
            "oriented_source": osrc,
            "oriented_target": otgt,
            "direction": direction,
            "direction_status": str(direct.get("direction_status", "not_inferred")),
            "tree_label": "formal_relation_aware_component_mst",
            "selected_from_tree_label": "v7.4.7.0_relation_aware_FINAL",
            "tree_form": "component_mst_forest",
        }
        rows.append(base)
    return pd.DataFrame(rows)


def root_supported_candidate_edges(
    roots: list[str],
    nodes: pd.DataFrame,
    u: pd.DataFrame,
    candidate: pd.DataFrame,
) -> pd.DataFrame:
    names = dict(zip(nodes["node_id"].astype(int), nodes["node_name"].astype(str)))
    source = candidate["source"].to_numpy(int)
    target = candidate["target"].to_numpy(int)
    eligible = candidate["trajectory_edge_eligible"].to_numpy(bool)
    rows = []
    for root_pos, root in enumerate(roots):
        membership = pd.to_numeric(u[f"U_{root}"], errors="coerce").fillna(0).to_numpy(float)
        mask = eligible & (membership[source] > EPS) & (membership[target] > EPS)
        frame = candidate.loc[mask].copy()
        frame["root_pos"] = root_pos
        frame["root_id"] = root
        frame["source_name"] = frame["source"].map(names)
        frame["target_name"] = frame["target"].map(names)
        frame["edge_cost"] = pd.to_numeric(frame["d_global"], errors="coerce")
        rows.append(frame)
    return pd.concat(rows, ignore_index=True, sort=False)


def relation_tables(
    roots: list[str],
    nodes: pd.DataFrame,
    node_relation: pd.DataFrame,
    edge_relation: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    pos = {root: i for i, root in enumerate(roots)}
    collision = node_relation.copy()
    collision["tree_k"] = collision["root_cluster"].map(pos)
    collision["tree_l"] = collision["tree_k"]
    collision["collision_score_v2"] = collision[
        [
            "collision_conflict_node_max",
            "collision_merge_node_max",
            "collision_boundary_node_max",
        ]
    ].max(axis=1)
    collision["collision_decision_confidence"] = collision["collision_score_v2"]
    collision["promotion_score_v2"] = collision["promotion_node_max"]
    collision["inhibition_score_v2"] = collision["inhibition_node_max"]
    collision["collision_decision"] = np.where(
        collision["collision_score_v2"] >= 0.15, "collision_supported", "weak_shared"
    )

    edge = edge_relation.copy()
    edge["root_pos"] = edge["root_cluster"].map(pos)
    edge["interaction_promotion"] = edge["promotion"]
    edge["interaction_inhibition"] = edge["inhibition"]
    edge["interaction_conflict"] = edge["collision_conflict"]
    edge["interaction_merge"] = edge["collision_merge"]
    edge["interaction_boundary"] = edge["collision_boundary"]

    promotion = edge.loc[edge["promotion"] > 0, ["root_pos", "source", "target", "promotion"]].copy()
    promotion = promotion.rename(columns={"root_pos": "tree_k", "promotion": "promotion_score"})
    promotion["tree_l"] = promotion["tree_k"]
    promotion["node_id"] = promotion["source"]
    promotion["node_name"] = promotion["node_id"].map(
        dict(zip(nodes["node_id"].astype(int), nodes["node_name"].astype(str)))
    )
    promotion["passes_threshold"] = promotion["promotion_score"] >= 0.15

    inhibition = edge.loc[edge["inhibition"] > 0, ["root_pos", "source", "target", "inhibition"]].copy()
    inhibition = inhibition.rename(
        columns={
            "root_pos": "target_tree",
            "source": "node_id",
            "inhibition": "inhibition_score",
        }
    )
    inhibition["inhibiting_tree"] = inhibition["target_tree"]
    inhibition["node_name"] = inhibition["node_id"].map(
        dict(zip(nodes["node_id"].astype(int), nodes["node_name"].astype(str)))
    )
    inhibition["passes_threshold"] = inhibition["inhibition_score"] >= 0.15
    return {
        "collision_decision_v2.csv": collision,
        "interaction_node_scores_v2.csv": collision,
        "interaction_edge_scores_v2.csv": edge,
        "promotion_scores.csv": promotion,
        "inhibition_scores.csv": inhibition,
    }


def write_current_metacell_h5ad(
    nodes: pd.DataFrame,
    mapping: pd.DataFrame,
    dense_path: Path,
    target: Path,
) -> str:
    """Create the lightweight current-node h5ad required by legacy renderers."""
    dense = pd.read_csv(
        dense_path,
        usecols=lambda col: str(col).lower()
        in {"spatial_1", "spatial_2", "umap_1", "umap_2"},
    )
    mapping = mapping.sort_values("cell_index").reset_index(drop=True)
    if len(dense) != len(mapping):
        raise ValueError(
            f"Dense coordinate rows {len(dense)} != mapping rows {len(mapping)}"
        )
    coords = pd.DataFrame(
        {
            "node_name": mapping["metacell_id"].astype(str).to_numpy(),
            "spatial_1": pd.to_numeric(dense["spatial_1"], errors="coerce"),
            "spatial_2": pd.to_numeric(dense["spatial_2"], errors="coerce"),
            "umap_1": pd.to_numeric(dense["umap_1"], errors="coerce"),
            "umap_2": pd.to_numeric(dense["umap_2"], errors="coerce"),
        }
    )
    centroids = coords.groupby("node_name", sort=False).mean().reset_index()
    ordered = nodes.copy()
    ordered["node_name"] = ordered["node_name"].astype(str)
    ordered = ordered.sort_values("node_id").reset_index(drop=True)
    ordered = ordered.merge(centroids, on="node_name", how="left", validate="one_to_one")
    if ordered[["spatial_1", "spatial_2", "umap_1", "umap_2"]].isna().any().any():
        missing = ordered.loc[
            ordered[["spatial_1", "spatial_2"]].isna().any(axis=1), "node_name"
        ].tolist()
        raise ValueError(f"Current metacells missing plotting coordinates: {missing[:8]}")

    feature_cols = [
        col
        for col in ordered.columns
        if col.startswith("frac_")
        or col
        in {
            "annotation_purity",
            "compartment_purity",
            "compartment_entropy",
            "unresolved_cell_fraction",
        }
    ]
    if not feature_cols:
        feature_cols = ["n_cells"]
    matrix = (
        ordered[feature_cols]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .to_numpy(np.float32)
    )
    obs_cols = [
        col
        for col in [
            "annotation_label",
            "major_compartment",
            "process_scope",
            "n_cells",
            "source_cluster_id",
        ]
        if col in ordered.columns
    ]
    obs = ordered[obs_cols].copy()
    obs.index = pd.Index(ordered["node_name"].astype(str), name="metacell")
    var = pd.DataFrame(index=pd.Index(feature_cols, name="feature"))
    adata = ad.AnnData(X=sparse.csr_matrix(matrix), obs=obs, var=var)
    adata.obsm["spatial"] = ordered[["spatial_1", "spatial_2"]].to_numpy(np.float32)
    adata.obsm["X_umap"] = ordered[["umap_1", "umap_2"]].to_numpy(np.float32)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    adata.write_h5ad(target, compression="gzip")
    return "deterministic_current_node_h5ad"


def build_dataset(
    project: Path,
    bundle: Path,
    formal: Path,
    output: Path,
    dataset: str,
    theta: float,
) -> dict[str, object]:
    data_dir = bundle / "data" / dataset
    tree_dir = formal / "trees" / dataset
    direction_dir = formal / "direction" / dataset
    run_dir = output / "trees_v6_cmi_e" / f"{dataset}_metacell"
    run_dir.mkdir(parents=True, exist_ok=True)

    nodes = pd.read_csv(data_dir / "biological_node_domains.csv")
    selected = pd.read_csv(data_dir / "selected_root_clusters.csv")
    candidate = standardize_candidate(pd.read_csv(data_dir / "candidate_graph_edges.csv"))
    anchors = pd.read_csv(tree_dir / "ROOT_ANCHOR_SETS.csv")
    u = pd.read_csv(tree_dir / "U_BY_NODE.csv").sort_values("node_id").reset_index(drop=True)
    a_sharp = (
        pd.read_csv(tree_dir / "A_SHARP_BY_NODE.csv")
        .sort_values("node_id")
        .reset_index(drop=True)
    )
    mst = pd.read_csv(tree_dir / "COMPONENT_MST_EDGES.csv")
    directed = pd.read_csv(direction_dir / "DIRECTED_COMPONENT_MST_EDGES.csv")
    pseudotime = pd.read_csv(direction_dir / "NODE_PSEUDOTIME_BY_ROOT_COMPONENT.csv")
    edge_relation = pd.read_csv(tree_dir / "EDGE_RELATION_SCORES.csv")
    node_relation = pd.read_csv(tree_dir / "NODE_RELATION_SCORES.csv")

    roots = selected["root_id"].astype(str).tolist()
    reps = representative_anchors(anchors, nodes)
    rep_by_root = reps.set_index("root_cluster")
    root_indices = {root: int(rep_by_root.loc[root, "root_index"]) for root in roots}

    resolved_rows = []
    for root_pos, root in enumerate(roots):
        sel = selected[selected["root_id"].astype(str) == root].iloc[0]
        rep = rep_by_root.loc[root]
        resolved_rows.append(
            {
                "dataset": f"{dataset}_metacell",
                "root_rank": root_pos + 1,
                "root_pos": root_pos,
                "root_id": root,
                "x": float(sel.get("x", np.nan)),
                "y": float(sel.get("y", np.nan)),
                "root_type": str(sel.get("root_type", "AMCP root cluster")),
                "root_method": "AMCP cluster root -> exact weighted metacell anchors",
                "root_col_used": "root_cluster",
                "original_root_value": root,
                "resolved_index": int(rep["root_index"]),
                "resolved_obs_name": str(rep["anchor_metacell"]),
                "resolution_mode": "highest_mass_exact_anchor_for_legacy_star_only",
                "resolved_x": np.nan,
                "resolved_y": np.nan,
                "subset_index": int(rep["root_index"]),
                "subset_obs_name": str(rep["anchor_metacell"]),
                "exact_anchor_count": int((anchors["root_cluster"].astype(str) == root).sum()),
            }
        )
    resolved = pd.DataFrame(resolved_rows)
    resolved.to_csv(run_dir / "resolved_roots.csv", index=False, encoding="utf-8-sig")

    soft, diagnostics, soft_summary = build_soft_tables(
        dataset, roots, root_indices, nodes, a_sharp, theta
    )
    soft.to_csv(run_dir / "soft_membership.csv", index=False, encoding="utf-8-sig")
    diagnostics.to_csv(
        run_dir / "multi_root_membership_diagnostics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    soft_summary.to_csv(
        run_dir / "multi_root_membership_summary.csv", index=False, encoding="utf-8-sig"
    )

    supported = root_supported_candidate_edges(roots, nodes, u, candidate)
    supported.to_csv(
        run_dir / "root_supported_candidate_edges.csv", index=False, encoding="utf-8-sig"
    )
    candidate.to_csv(run_dir / "candidate_graph_edges.csv", index=False, encoding="utf-8-sig")

    final_edges = formal_tree_edges(
        dataset,
        roots,
        root_indices,
        nodes,
        mst,
        directed,
        pseudotime,
        candidate,
    )
    for filename in [
        "final_selected_tree_edges.csv",
        "final_selected_backbone_tree_edges.csv",
        "root_specific_tree_edges.csv",
    ]:
        final_edges.to_csv(run_dir / filename, index=False, encoding="utf-8-sig")

    tree_summary = (
        final_edges.groupby(["root_pos", "root_index"], as_index=False)
        .agg(tree_edges=("source", "size"), n_components=("component_id", "nunique"))
    )
    tree_summary["tree_nodes"] = tree_summary["tree_edges"] + tree_summary["n_components"]
    tree_summary["tree_label"] = "formal_relation_aware_component_mst"
    tree_summary["tree_form"] = "component_mst_forest"
    tree_summary.to_csv(run_dir / "tree_summaries.csv", index=False, encoding="utf-8-sig")
    tree_summary.to_csv(
        run_dir / "final_selected_tree_summaries.csv", index=False, encoding="utf-8-sig"
    )

    pt = pseudotime.copy()
    pt["root_pos"] = pt["root_cluster"].map({r: i for i, r in enumerate(roots)})
    pt["tree_label"] = "formal_relation_aware_component_mst"
    pt["tree_distance_pseudotime"] = pt["tree_distance_from_exact_anchor"]
    pt["normalized_tree_distance"] = pt["normalized_tree_distance"]
    pt["membership_pseudotime"] = pt["membership_distance"]
    pt["progression_score_pseudotime"] = pt["initial_hybrid_pseudotime"]
    pt["hybrid_pseudotime"] = pt["constrained_pseudotime"]
    pt["selected_pseudotime"] = pt["constrained_pseudotime"]
    pt["selected_pseudotime_method"] = "exact_anchor_constrained"
    pt["selected_from_tree_label"] = "v7.4.7.0_relation_aware_FINAL"
    pt[
        [
            "root_pos",
            "node_id",
            "tree_label",
            "tree_distance_pseudotime",
            "normalized_tree_distance",
            "membership_pseudotime",
            "progression_score_pseudotime",
            "hybrid_pseudotime",
            "selected_pseudotime",
            "selected_pseudotime_method",
            "selected_from_tree_label",
            "component_id",
            "direction_status",
        ]
    ].to_csv(run_dir / "final_selected_pseudotime.csv", index=False, encoding="utf-8-sig")
    pt[
        [
            "root_pos",
            "node_id",
            "tree_label",
            "tree_distance_pseudotime",
            "normalized_tree_distance",
            "membership_pseudotime",
            "progression_score_pseudotime",
            "hybrid_pseudotime",
            "selected_pseudotime",
            "selected_pseudotime_method",
            "selected_from_tree_label",
        ]
    ].to_csv(run_dir / "pseudotime_table.csv", index=False, encoding="utf-8-sig")

    legacy_relations = relation_tables(roots, nodes, node_relation, edge_relation)
    hotspot_path = (
        project
        / "outputs"
        / "CB_figure_v7_4_7_relation_aware_FINAL"
        / "05_tree_tree_relations"
        / dataset
        / "NODE_RELATION_HOTSPOTS.csv"
    )
    if hotspot_path.is_file():
        hotspots = pd.read_csv(hotspot_path)
        root_pos = {root: index for index, root in enumerate(roots)}
        events = hotspots[hotspots["rank"] <= 30].copy()
        events["tree_k"] = events["root_a"].map(root_pos)
        events["tree_l"] = events["root_b"].map(root_pos)
        events["collision_score_v2"] = np.where(
            events["relation"].eq("collision"), events["score"], 0.0
        )
        events["promotion_score_v2"] = np.where(
            events["relation"].eq("promotion"), events["score"], 0.0
        )
        events["inhibition_score_v2"] = np.where(
            events["relation"].eq("inhibition"), events["score"], 0.0
        )
        events["collision_decision_confidence"] = events["collision_score_v2"]
        events["collision_decision"] = np.where(
            events["relation"].eq("collision") & (events["score"] >= 0.15),
            "collision_supported",
            "weak_shared",
        )
        legacy_relations["interaction_node_scores_v2.csv"] = events
        legacy_relations["collision_decision_v2.csv"] = events
        promo = events[events["relation"].eq("promotion")].copy()
        promo["promotion_score"] = promo["score"]
        promo["passes_threshold"] = promo["score"] >= 0.15
        legacy_relations["promotion_scores.csv"] = promo
        inhib = events[events["relation"].eq("inhibition")].copy()
        inhib["target_tree"] = inhib["tree_k"]
        inhib["inhibiting_tree"] = inhib["tree_l"]
        inhib["inhibition_score"] = inhib["score"]
        inhib["passes_threshold"] = inhib["score"] >= 0.15
        legacy_relations["inhibition_scores.csv"] = inhib
    for filename, table in legacy_relations.items():
        table.to_csv(run_dir / filename, index=False, encoding="utf-8-sig")

    meta_target = output / "metacell_inputs" / f"{dataset}_metacell.h5ad"
    mapping_source = data_dir / "cell_to_metacell.csv"
    mapping_target = output / "metacells" / dataset / "cell_to_metacell.csv"
    mapping_link_mode = link_or_copy(mapping_source, mapping_target)

    dense_source = project / "data" / "raw_cell_dense_embedding_bundle" / dataset
    dense_target = output / "outputs" / "raw_cell_dense_embedding_bundle" / dataset
    dense_modes = {}
    for filename in [
        "raw_cell_dense_coordinates.csv.gz",
        f"{dataset}_raw_cell_umap.csv.gz",
        "raw_cells.h5ad",
        "metacells_80.h5ad",
        "cell_to_metacell.csv",
    ]:
        source = dense_source / filename
        if source.is_file():
            dense_modes[filename] = link_or_copy(source, dense_target / filename)
    mapping_table = pd.read_csv(mapping_source)
    meta_link_mode = write_current_metacell_h5ad(
        nodes,
        mapping_table,
        dense_source / "raw_cell_dense_coordinates.csv.gz",
        meta_target,
    )

    provenance = {
        "dataset": dataset,
        "formal_method_id": "v7.4.7.0_all7_collision_promotion_inhibition_FINAL",
        "n_roots": len(roots),
        "n_nodes": len(nodes),
        "n_candidate_edges": len(candidate),
        "n_root_supported_candidate_edge_rows": len(supported),
        "n_formal_mst_edges": len(final_edges),
        "n_direction_rows": len(directed),
        "soft_assignment_source": "A_SHARP_BY_NODE.csv",
        "candidate_source": str(data_dir / "candidate_graph_edges.csv"),
        "tree_source": str(tree_dir / "COMPONENT_MST_EDGES.csv"),
        "direction_source": str(direction_dir / "DIRECTED_COMPONENT_MST_EDGES.csv"),
        "representative_star_rule": "highest cluster_mass_weight exact anchor per root cluster",
        "metacell_link_mode": meta_link_mode,
        "mapping_link_mode": mapping_link_mode,
        "dense_link_modes": dense_modes,
        "method_changed": False,
    }
    (run_dir / "ADAPTER_PROVENANCE.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return provenance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("NicheForest_v7_4_6_all7_reproduction_bundle"),
    )
    parser.add_argument(
        "--formal-root",
        type=Path,
        default=Path("outputs/v7_4_7_0_all7_relation_aware_FINAL"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/v7_4_7_legacy_visualization_adapter"),
    )
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--theta", type=float, default=0.30)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project = args.project_root.resolve()
    bundle = (project / args.bundle).resolve() if not args.bundle.is_absolute() else args.bundle
    formal = (
        (project / args.formal_root).resolve()
        if not args.formal_root.is_absolute()
        else args.formal_root
    )
    output = (project / args.output).resolve() if not args.output.is_absolute() else args.output
    output.mkdir(parents=True, exist_ok=True)
    rows = [
        build_dataset(project, bundle, formal, output, dataset, float(args.theta))
        for dataset in args.datasets
    ]
    pd.DataFrame(rows).to_csv(
        output / "ADAPTER_DATASET_MANIFEST.csv", index=False, encoding="utf-8-sig"
    )
    files = []
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "ADAPTER_FILE_MANIFEST.csv":
            files.append(
                {
                    "path": str(path.relative_to(output)),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    pd.DataFrame(files).to_csv(
        output / "ADAPTER_FILE_MANIFEST.csv", index=False, encoding="utf-8-sig"
    )
    status = {
        "status": "PASS_ALL7_LEGACY_VISUALIZATION_ADAPTER",
        "datasets": list(args.datasets),
        "formal_method_id": "v7.4.7.0_all7_collision_promotion_inhibition_FINAL",
        "method_changed": False,
    }
    (output / "STATUS.json").write_text(
        json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(status, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
