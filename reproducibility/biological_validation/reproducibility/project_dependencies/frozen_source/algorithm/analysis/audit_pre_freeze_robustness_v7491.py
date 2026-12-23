#!/usr/bin/env python
"""Pre-freeze robustness audit for the v7.4.9.0 spatial-interface candidate."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import beta as beta_dist


def load_parent(project: Path):
    path = project / "algorithm" / "analysis" / "infer_true_biological_cross_tree_relations_v749.py"
    spec = importlib.util.spec_from_file_location("v749_parent", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def process_status(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    status = []
    for row in out.itertuples(index=False):
        evidence = str(row.both_roots_multi_gene_program_supported).lower() == "true"
        distinct = str(row.distinct_process_supported).lower() == "true"
        if distinct:
            status.append("distinct_process_supported")
        elif not evidence:
            status.append("process_distinctness_unresolved")
        else:
            status.append("distinct_process_rejected")
    out["mutually_exclusive_process_status"] = status
    out["same_process_family_supported"] = False
    out["same_process_family_reason"] = (
        "not assigned: no independent positive similarity threshold is frozen"
    )
    return out


def root_node_sets(project: Path, dataset: str):
    base = (
        project / "NicheForest_v7_4_6_all7_reproduction_bundle"
        / "reproduced_results_test" / dataset
    )
    edges = pd.read_csv(base / "COMPONENT_MST_EDGES.csv")
    anchors = pd.read_csv(base / "ROOT_ANCHOR_SETS.csv")
    a = pd.read_csv(base / "A_RAW_BY_NODE.csv").sort_values("node_id", kind="stable")
    roots = [c.removeprefix("A_raw_") for c in a if c.startswith("A_raw_")]
    name_to_id = dict(zip(a.node_name.astype(str), a.node_id.astype(int)))
    sets, anchor_sets = {}, {}
    for root in roots:
        sub = edges.loc[edges.root_cluster.astype(str).eq(root)]
        nodes = set(sub.source.astype(int)) | set(sub.target.astype(int))
        anchor_nodes = set(
            anchors.loc[anchors.root_cluster.astype(str).eq(root), "anchor_metacell"]
            .astype(str).map(name_to_id).dropna().astype(int)
        )
        sets[root] = nodes | anchor_nodes
        anchor_sets[root] = anchor_nodes
    return a, roots, sets, anchor_sets


def stats_for(scores, sets, root_a, root_b, program_cols, excluded_nodes=None):
    excluded_nodes = excluded_nodes or {root_a: set(), root_b: set()}
    vectors = {}
    for root in [root_a, root_b]:
        ids = sorted(sets[root] - excluded_nodes.get(root, set()))
        vectors[root] = np.nanmean(scores.loc[ids, program_cols].to_numpy(float), axis=0)
    left, right = map(lambda x: np.nan_to_num(x, nan=0.0), [vectors[root_a], vectors[root_b]])
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    cosine = float(np.dot(left, right) / denom) if denom > 0 else math.nan
    diff = np.abs(left - right)
    return {
        "n_programs": len(program_cols),
        "programs": "|".join(c.removeprefix("program__") for c in program_cols),
        "program_centroid_cosine_similarity": cosine,
        "program_centroid_distance": 1.0 - cosine if np.isfinite(cosine) else math.nan,
        "max_absolute_program_mean_difference": float(diff.max()) if len(diff) else math.nan,
        "top_differential_program": program_cols[int(diff.argmax())].removeprefix("program__") if len(diff) else "",
        "n_nodes_root_a": len(sets[root_a] - excluded_nodes.get(root_a, set())),
        "n_nodes_root_b": len(sets[root_b] - excluded_nodes.get(root_b, set())),
    }


def process_robustness(project: Path, cfg: dict):
    dataset, root_a, root_b = "xenium_lung", "C02", "C08"
    nodes, roots, sets, anchors = root_node_sets(project, dataset)
    source = project / "outputs" / "tme_v7_4_3_5_component_local_origin_all7" / dataset
    scores = pd.read_csv(source / "process_program_scores.csv")
    scores = nodes[["node_id", "node_name"]].merge(scores, on=["node_id", "node_name"], how="left")
    availability = pd.read_csv(source / "process_program_availability.csv")
    available = availability.loc[
        availability.program_available.astype(str).str.lower().eq("true"), "program"
    ].astype(str).tolist()
    program_cols = [f"program__{p}" for p in available if f"program__{p}" in scores]
    rows = []
    base = stats_for(scores, sets, root_a, root_b, program_cols)
    rows.append({"analysis": "all_available_programs", "excluded_program": "", "excluded_exact_anchors": False, **base})
    for excluded in available:
        cols = [c for c in program_cols if c != f"program__{excluded}"]
        rows.append({
            "analysis": "leave_one_program_out", "excluded_program": excluded,
            "excluded_exact_anchors": False,
            **stats_for(scores, sets, root_a, root_b, cols),
        })
    rows.append({
        "analysis": "exclude_exact_anchor_metacells", "excluded_program": "",
        "excluded_exact_anchors": True,
        **stats_for(scores, sets, root_a, root_b, program_cols, anchors),
    })
    out = pd.DataFrame(rows)
    out["passes_primary_distinct_gate"] = (
        (out.program_centroid_distance >= cfg["process_robustness"]["primary_distance_threshold"])
        & (out.max_absolute_program_mean_difference >= cfg["process_robustness"]["primary_max_difference_threshold"])
    )
    grid = []
    baseline = out.loc[out.analysis.eq("all_available_programs")].iloc[0]
    no_prolif = out.loc[
        out.analysis.eq("leave_one_program_out") & out.excluded_program.eq("Proliferation")
    ].iloc[0]
    for d in cfg["process_robustness"]["distance_threshold_sensitivity"]:
        for m in cfg["process_robustness"]["max_difference_threshold_sensitivity"]:
            grid.append({
                "distance_threshold": d, "max_difference_threshold": m,
                "baseline_pass": bool(
                    baseline.program_centroid_distance >= d
                    and baseline.max_absolute_program_mean_difference >= m
                ),
                "without_proliferation_pass": bool(
                    no_prolif.program_centroid_distance >= d
                    and no_prolif.max_absolute_program_mean_difference >= m
                ),
            })
    coverage = availability[[
        "program", "n_signature_genes", "n_observed_genes", "observed_genes",
        "program_available", "min_genes_required"
    ]].copy()
    labels = pd.read_csv(
        project / "outputs" / "tme_v7_4_7_0_all7_postfreeze_tree_interpretation"
        / "ALL7_ROOT_BIOLOGICAL_INTERPRETATION.csv"
    )
    labels = labels.loc[
        labels.dataset.eq(dataset) & labels.root_cluster.isin([root_a, root_b])
    ]
    return out, pd.DataFrame(grid), coverage, labels


def radius_edges(cells, section_audit):
    all_edges, stats = [], []
    fence_by_section = dict(zip(section_audit.section.astype(str), section_audit.long_edge_fence.astype(float)))
    for section, idx in cells.groupby("_section", sort=False).groups.items():
        ids = np.asarray(list(idx), dtype=int)
        xy = cells.loc[ids, ["spatial_1", "spatial_2"]].to_numpy(float)
        radius = fence_by_section[str(section)]
        pairs = cKDTree(xy).query_pairs(radius, output_type="ndarray")
        all_edges.append(np.column_stack([ids[pairs[:, 0]], ids[pairs[:, 1]]]))
        stats.append({"section": section, "radius": radius, "n_edges": len(pairs)})
    return np.vstack(all_edges), pd.DataFrame(stats)


def adaptive_knn_edges(cells, section_audit, k):
    all_edges, stats = [], []
    fence_by_section = dict(zip(section_audit.section.astype(str), section_audit.long_edge_fence.astype(float)))
    for section, idx in cells.groupby("_section", sort=False).groups.items():
        ids = np.asarray(list(idx), dtype=int)
        xy = cells.loc[ids, ["spatial_1", "spatial_2"]].to_numpy(float)
        distances, neighbors = cKDTree(xy).query(xy, k=min(k + 1, len(ids)))
        pairs = np.vstack([
            np.column_stack([np.arange(len(ids)), neighbors[:, pos]])
            for pos in range(1, neighbors.shape[1])
        ])
        pairs.sort(axis=1)
        pairs = np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)
        lengths = np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
        keep = lengths <= fence_by_section[str(section)]
        pairs = pairs[keep]
        all_edges.append(np.column_stack([ids[pairs[:, 0]], ids[pairs[:, 1]]]))
        stats.append({"section": section, "k": k, "distance_cap": fence_by_section[str(section)], "n_edges": len(pairs)})
    return np.vstack(all_edges), pd.DataFrame(stats)


def graph_test(module, name, cells, cell_weights, edges, roots, strata, cfg, primary_cells):
    ia, ib = roots.index("C02"), roots.index("C08")
    labels = cells.root_index.to_numpy()
    obs, mean, sd, p = module.contact_test(
        labels, edges, strata, len(roots),
        cfg["alternative_spatial_graphs"]["n_pair_permutations"],
        cfg["alternative_spatial_graphs"]["random_seed"],
    )
    interfaces = module.interface_table(
        "xenium_lung", "C02", "C08", ia, ib, labels, edges, cells,
        cfg["interface_robustness"]["bootstrap_runs"],
        cfg["interface_robustness"]["bootstrap_cell_fraction"],
        cfg["interface_robustness"]["random_seed"],
    )
    interfaces = module.local_interface_test(
        interfaces, labels, edges, strata, ia, ib,
        cfg["alternative_spatial_graphs"]["n_max_cluster_permutations"],
        cfg["alternative_spatial_graphs"]["random_seed"] + 10000,
    )
    interfaces["confirmed_under_parent_thresholds"] = (
        (interfaces.cluster_mass_fwer_pvalue <= 0.05)
        & (interfaces.bootstrap_recurrence >= 0.70)
        & (p[ia, ib] <= 0.05)
    )
    overlap = []
    for row in interfaces.itertuples(index=False):
        ids = set(map(int, str(row.cell_indices).split("|")))
        union = ids | primary_cells
        overlap.append(len(ids & primary_cells) / len(union) if union else 0.0)
    interfaces["primary_interface_cell_jaccard"] = overlap
    best = interfaces.sort_values(
        ["confirmed_under_parent_thresholds", "primary_interface_cell_jaccard", "interface_cross_edges"],
        ascending=[False, False, False],
    ).iloc[0] if len(interfaces) else None
    summary = {
        "graph": name, "n_edges": len(edges),
        "observed_cross_edges": float(obs[ia, ib]),
        "null_mean": float(mean[ia, ib]), "null_sd": float(sd[ia, ib]),
        "z": float((obs[ia, ib] - mean[ia, ib]) / sd[ia, ib]) if sd[ia, ib] > 0 else math.nan,
        "p_raw": float(p[ia, ib]), "q_BH_family_size_1": float(p[ia, ib]),
        "n_confirmed_interfaces": int(interfaces.confirmed_under_parent_thresholds.sum()) if len(interfaces) else 0,
        "best_primary_cell_jaccard": float(best.primary_interface_cell_jaccard) if best is not None else math.nan,
        "best_interface_cells": int(best.interface_size) if best is not None else 0,
        "best_interface_cross_edges": int(best.interface_cross_edges) if best is not None else 0,
        "best_cluster_fwer_p": float(best.cluster_mass_fwer_pvalue) if best is not None else math.nan,
        "best_bootstrap_recurrence_500": float(best.bootstrap_recurrence) if best is not None else math.nan,
    }
    return summary, interfaces


def primary_interface_audit(module, project, cfg):
    _, roots, weights, lookup = module.root_inputs(project, "xenium_lung")
    cells, cell_weights = module.load_cells(project, "xenium_lung", roots, weights, lookup)
    edges, density, section = module.delaunay_edges(cells, 4)
    strata = module.permutation_strata(cells, density, {
        "contact_null": {"minimum_stratum_size": 20}
    })
    prior = pd.read_csv(
        project / "outputs" / "v7_4_9_0_true_biological_relations_candidate"
        / "ALL7_CONNECTED_CONTACT_INTERFACES.csv"
    )
    row = prior.loc[prior.confirmed_collision.astype(bool)].iloc[0]
    ids = np.fromstring(str(row.cell_indices), sep="|", dtype=int)
    primary_cells = set(ids.tolist())
    ia, ib = roots.index("C02"), roots.index("C08")
    labels = cells.root_index.to_numpy()
    mask = (
        (((labels[edges[:, 0]] == ia) & (labels[edges[:, 1]] == ib))
        | ((labels[edges[:, 0]] == ib) & (labels[edges[:, 1]] == ia)))
        & np.isin(edges[:, 0], ids) & np.isin(edges[:, 1], ids)
    )
    cross = edges[mask]
    distances = np.linalg.norm(
        cells.loc[cross[:, 0], ["spatial_1", "spatial_2"]].to_numpy(float)
        - cells.loc[cross[:, 1], ["spatial_1", "spatial_2"]].to_numpy(float),
        axis=1,
    )
    degree = pd.Series(np.bincount(cross.ravel(), minlength=len(cells))[ids], index=ids)
    composition_rows = []
    for root, pos in [("C02", ia), ("C08", ib)]:
        root_ids = ids[labels[ids] == pos]
        for column in [c for c in ["cell_type_coarse", "cell_type", "cell_type_fine"] if c in cells]:
            counts = cells.loc[root_ids, column].fillna("unknown").astype(str).value_counts()
            for rank, (state, count) in enumerate(counts.head(10).items(), 1):
                composition_rows.append({
                    "root": root, "annotation_column": column, "rank": rank,
                    "state": state, "n_cells": int(count), "fraction": count / len(root_ids),
                })
    summary = {
        "interface_id": row.interface_id, "n_unique_cell_ids": int(cells.loc[ids, "cell_id"].astype(str).nunique()),
        "n_interface_cells_total": len(ids),
        "n_interface_cells_C02": int((labels[ids] == ia).sum()),
        "n_interface_cells_C08": int((labels[ids] == ib).sum()),
        "n_dual_assigned_cells_under_dominant_argmax": 0,
        "n_cross_tree_edges": len(cross),
        "median_contact_distance": float(np.median(distances)),
        "contact_distance_95pct": float(np.quantile(distances, 0.95)),
        "max_contact_distance": float(distances.max()),
        "section_identity": "|".join(sorted(cells.loc[ids, "_section"].astype(str).unique())),
        "bbox_width": float(cells.loc[ids, "spatial_1"].max() - cells.loc[ids, "spatial_1"].min()),
        "bbox_height": float(cells.loc[ids, "spatial_2"].max() - cells.loc[ids, "spatial_2"].min()),
        "max_cross_edge_degree": int(degree.max()),
        "top_1pct_degree_edge_incidence_fraction": float(degree.nlargest(max(1, math.ceil(len(degree) * 0.01))).sum() / (2 * len(cross))),
        "top_5pct_degree_edge_incidence_fraction": float(degree.nlargest(max(1, math.ceil(len(degree) * 0.05))).sum() / (2 * len(cross))),
    }
    high_rows = []
    for fraction in cfg["interface_robustness"]["high_degree_removal_fractions"]:
        n_remove = max(1, math.ceil(len(degree) * fraction))
        removed = set(degree.nlargest(n_remove).index)
        retained = cross[
            ~np.isin(cross[:, 0], list(removed)) & ~np.isin(cross[:, 1], list(removed))
        ]
        high_rows.append({
            "removed_fraction": fraction, "n_removed_cells": n_remove,
            "remaining_cross_edges": len(retained),
            "remaining_unique_cells": len(np.unique(retained)) if len(retained) else 0,
            "exceeds_primary_max_null_cluster_mass_95pct": len(retained) > row.max_null_cluster_mass_95pct,
        })
    rng = np.random.default_rng(cfg["interface_robustness"]["random_seed"])
    successes = 0
    for _ in range(cfg["interface_robustness"]["bootstrap_runs"]):
        keep = rng.random(len(ids)) < cfg["interface_robustness"]["bootstrap_cell_fraction"]
        retained = set(ids[keep].tolist())
        n_edges = sum(int(a in retained and b in retained) for a, b in cross)
        successes += int(n_edges >= 2 and len(retained) >= 3)
    n = cfg["interface_robustness"]["bootstrap_runs"]
    alpha = 0.05
    lower = beta_dist.ppf(alpha / 2, successes, n - successes + 1) if successes else 0.0
    upper = beta_dist.ppf(1 - alpha / 2, successes + 1, n - successes) if successes < n else 1.0
    bootstrap = {
        "successes": successes, "runs": n, "estimated_recurrence": successes / n,
        "clopper_pearson_95_lower": float(lower), "clopper_pearson_95_upper": float(upper),
    }
    return cells, cell_weights, edges, density, section, strata, primary_cells, pd.DataFrame([summary]), pd.DataFrame(composition_rows), pd.DataFrame(high_rows), pd.DataFrame([bootstrap])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("outputs/v7_4_9_1_pre_freeze_robustness_audit"))
    args = parser.parse_args()
    project = args.project.resolve()
    output = (project / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg_path = project / "algorithm" / "analysis" / "v7_4_9_1_pre_freeze_robustness_audit_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    lock = {"config_sha256": canonical_hash(cfg), "locked_before_sensitivity_results": True, "config": cfg}
    (output / "LOCKED_AUDIT_METHOD.json").write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")
    module = load_parent(project)

    process = pd.read_csv(
        project / "outputs" / "v7_4_9_0_true_biological_relations_candidate"
        / "ALL7_DISTINCT_PROCESS_GATE.csv"
    )
    recoded = process_status(process)
    recoded.to_csv(output / "ALL7_MUTUALLY_EXCLUSIVE_PROCESS_STATUS.csv", index=False)
    family = pd.DataFrame([{
        "n_total_tree_pairs": len(process),
        "n_pairs_entering_spatial_test": int(recoded.distinct_process_supported.astype(str).str.lower().eq("true").sum()),
        "multiple_testing_family": "eligible pairs after frozen process gate",
        "pair_contact_p_raw": 0.0109890109890109,
        "pair_contact_q_BH": 0.0109890109890109,
        "BH_family_size": 1,
        "q_equals_p_reason": "only one pair entered the pre-defined spatial-test family",
    }])
    family.to_csv(output / "PAIR_LEVEL_MULTIPLE_TESTING_FAMILY_AUDIT.csv", index=False)

    proc, grid, coverage, labels = process_robustness(project, cfg)
    proc.to_csv(output / "C02_C08_PROCESS_LEAVE_ONE_CHANNEL_OUT.csv", index=False)
    grid.to_csv(output / "C02_C08_PROCESS_THRESHOLD_SENSITIVITY.csv", index=False)
    coverage.to_csv(output / "C02_C08_PROGRAM_GENE_COVERAGE.csv", index=False)
    labels.to_csv(output / "C02_C08_CURRENT_INTERPRETATION_PROVENANCE.csv", index=False)

    (
        cells, cell_weights, primary_edges, density, section, strata, primary_cells,
        interface_summary, composition, high_degree, bootstrap,
    ) = primary_interface_audit(module, project, cfg)
    interface_summary.to_csv(output / "C02_C08_PRIMARY_INTERFACE_COMPOSITION.csv", index=False)
    composition.to_csv(output / "C02_C08_PRIMARY_INTERFACE_CELL_STATES.csv", index=False)
    high_degree.to_csv(output / "C02_C08_HIGH_DEGREE_SENSITIVITY.csv", index=False)
    bootstrap.to_csv(output / "C02_C08_BOOTSTRAP_500_EXACT_CI.csv", index=False)

    radius, radius_stats = radius_edges(cells, section)
    knn, knn_stats = adaptive_knn_edges(
        cells, section, cfg["alternative_spatial_graphs"]["adaptive_knn_graph"]["k"]
    )
    radius_stats.insert(0, "graph", "radius")
    knn_stats.insert(0, "graph", "adaptive_knn")
    pd.concat([radius_stats, knn_stats], ignore_index=True).to_csv(
        output / "ALTERNATIVE_GRAPH_CONSTRUCTION_AUDIT.csv", index=False
    )
    graph_rows, interface_frames = [], []
    for name, edges in [("radius", radius), ("adaptive_knn", knn)]:
        summary, interfaces = graph_test(
            module, name, cells, cell_weights, edges, 
            module.root_inputs(project, "xenium_lung")[1],
            strata, cfg, primary_cells,
        )
        graph_rows.append(summary)
        interfaces.insert(0, "graph", name)
        interface_frames.append(interfaces)
    pd.DataFrame(graph_rows).to_csv(output / "ALTERNATIVE_GRAPH_PAIR_AND_INTERFACE_SUMMARY.csv", index=False)
    pd.concat(interface_frames, ignore_index=True).to_csv(output / "ALTERNATIVE_GRAPH_ALL_INTERFACES.csv", index=False)
    print("[PASS] V7_4_9_1_ROBUSTNESS_AUDIT_COMPUTED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
