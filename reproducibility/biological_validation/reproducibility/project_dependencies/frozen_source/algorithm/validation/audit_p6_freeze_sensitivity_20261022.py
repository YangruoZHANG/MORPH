"""Read-only sensitivity audit of the frozen P6 breast candidate.

This script never overwrites P6, P8, or manuscript results. Rerooting is a
local diagnostic, not a replacement root-finding method or biological truth.
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
P6 = ROOT / "outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast"
P8 = ROOT / "outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation"
OUT = ROOT / "outputs/P6_freeze_audit_20261022"
OUT.mkdir(parents=True, exist_ok=True)

nodes = pd.read_csv(P6 / "phase_a/T0_STATE_NODE_ASSIGNMENTS.csv")
edges = pd.read_csv(P6 / "phase_a/T0_FINE_TRAJECTORY_EDGES.csv")
membership = pd.read_csv(P6 / "phase_a/P6_FROZEN_SOFT_MEMBERSHIP.csv")
composition = pd.read_csv(P6 / "P65_ROOT_CELL_TYPE_COMPOSITION.csv")
programs = pd.read_csv(P8 / "P8_CONTINUOUS_PSEUDOTIME_FUNCTIONS.csv")
scores = pd.read_csv(P8 / "P8_INDEPENDENT_SIGNATURE_SCORES.csv", usecols=["unit_id", "score_id", "score"])

root_audit = []
reroot_audit = []
early_root_audit = []
for root_id, local_nodes in nodes.groupby("root_id", sort=True):
    local_edges = edges.loc[edges.root_id.eq(root_id)]
    graph = nx.Graph()
    graph.add_nodes_from(local_nodes.node_id.astype(int))
    graph.add_weighted_edges_from(
        (int(row.source), int(row.target), float(row.edge_cost))
        for row in local_edges.itertuples(index=False)
    )
    root_rows = local_nodes.loc[local_nodes.is_root.astype(bool)]
    if len(root_rows) != 1:
        raise AssertionError(f"{root_id}: expected one root, found {len(root_rows)}")
    root_node = int(root_rows.iloc[0].node_id)
    tau = local_nodes.set_index("node_id").pseudotime.astype(float)
    original_distance = pd.Series(nx.single_source_dijkstra_path_length(graph, root_node))
    original_rho = float(spearmanr(tau.loc[original_distance.index], original_distance).statistic)
    root_audit.append(
        {
            "root_id": root_id,
            "root_node": root_node,
            "n_nodes": len(local_nodes),
            "n_edges": len(local_edges),
            "connected": nx.is_connected(graph),
            "tree": nx.is_tree(graph),
            "candidate_legal_fraction": float(local_edges.candidate_legal.astype(bool).mean()),
            "tau_vs_root_weighted_distance_rho": original_rho,
        }
    )
    old_late = set(tau.nlargest(max(1, round(len(tau) * 0.1))).index)
    # Only adjacent vertices are tested. This probes local anchor uncertainty
    # without searching the tree for a root that optimizes a desired result.
    for alternate in sorted(graph.neighbors(root_node)):
        alternative = pd.Series(nx.single_source_dijkstra_path_length(graph, alternate))
        rho = float(spearmanr(tau.loc[alternative.index], alternative).statistic)
        alt_late = set(alternative.nlargest(len(old_late)).index)
        reroot_audit.append(
            {
                "root_id": root_id,
                "original_root": root_node,
                "alternate_adjacent_root": alternate,
                "edge_cost_from_original_root": graph[root_node][alternate]["weight"],
                "tau_rank_rho_after_reroot": rho,
                "late_decile_jaccard_after_reroot": len(old_late & alt_late) / len(old_late | alt_late),
            }
        )
    for fraction in (0.05, 0.10):
        early = local_nodes.loc[local_nodes.pseudotime.le(local_nodes.pseudotime.quantile(fraction))]
        for alternate in sorted(set(early.node_id.astype(int)) - {root_node}):
            alternative = pd.Series(nx.single_source_dijkstra_path_length(graph, alternate))
            alt_late = set(alternative.nlargest(len(old_late)).index)
            early_root_audit.append(
                {
                    "root_id": root_id,
                    "early_quantile": fraction,
                    "alternate_early_root": alternate,
                    "tau_rank_rho_after_reroot": float(spearmanr(tau.loc[alternative.index], alternative).statistic),
                    "late_decile_jaccard_after_reroot": len(old_late & alt_late) / len(old_late | alt_late),
                }
            )

root_frame = pd.DataFrame(root_audit)
root_frame.to_csv(OUT / "ROOT_GRAPH_AND_PSEUDOTIME_AUDIT.csv", index=False)
reroot_frame = pd.DataFrame(reroot_audit)
reroot_frame.to_csv(OUT / "ADJACENT_ROOT_SENSITIVITY.csv", index=False)
early_root_frame = pd.DataFrame(early_root_audit)
early_root_frame.to_csv(OUT / "EARLY_REGION_ROOT_SENSITIVITY.csv", index=False)

support = membership[["R0", "R1", "R2"]].to_numpy(dtype=float)
support_audit = []
for threshold in (0.1, 0.2, 0.3, 0.5):
    count = (support >= threshold).sum(axis=1)
    support_audit.append(
        {
            "threshold": threshold,
            "at_least_one_root": int((count >= 1).sum()),
            "at_least_two_roots": int((count >= 2).sum()),
            "exactly_one_root": int((count == 1).sum()),
            "no_root": int((count == 0).sum()),
        }
    )
pd.DataFrame(support_audit).to_csv(OUT / "SOFT_SUPPORT_THRESHOLD_SENSITIVITY.csv", index=False)

counts = nodes.groupby("unit_id").root_id.nunique()
exclusive_units = set(counts.loc[counts.eq(1)].index)
qualifying = programs.loc[programs.qualifying_progression.astype(bool)].copy()
node_scores = nodes[["root_id", "branch_id", "unit_id", "pseudotime", "membership"]].merge(
    scores, on="unit_id", how="inner", validate="many_to_many"
)
node_scores["exclusive_root_node"] = node_scores.unit_id.isin(exclusive_units)
node_scores = node_scores.merge(
    qualifying[["root_id", "branch_id", "score_id", "spearman_rho"]],
    on=["root_id", "branch_id", "score_id"],
    how="inner",
    validate="many_to_one",
)

rng = np.random.default_rng(20261022)
trend_audit = []
for (root_id, branch_id, score_id), group in node_scores.groupby(
    ["root_id", "branch_id", "score_id"], sort=True
):
    if len(group) < 8:
        continue
    full_rho = float(spearmanr(group.pseudotime, group.score).statistic)
    exclusive = group.loc[group.exclusive_root_node]
    exclusive_rho = (
        float(spearmanr(exclusive.pseudotime, exclusive.score).statistic)
        if len(exclusive) >= 8
        else np.nan
    )
    threshold_rho = {}
    for threshold in (0.5, 0.7):
        high_support = group.loc[group.membership.ge(threshold)]
        threshold_rho[str(threshold)] = (
            float(spearmanr(high_support.pseudotime, high_support.score).statistic)
            if len(high_support) >= 8
            else np.nan
        )
    sampled = []
    for _ in range(200):
        sample = rng.choice(len(group), size=max(8, round(0.8 * len(group))), replace=False)
        sampled.append(float(spearmanr(group.pseudotime.iloc[sample], group.score.iloc[sample]).statistic))
    sampled = np.asarray(sampled)
    trend_audit.append(
        {
            "root_id": root_id,
            "branch_id": branch_id,
            "score_id": score_id,
            "n_full": len(group),
            "n_exclusive": len(exclusive),
            "reported_rho": float(group.spearman_rho.iloc[0]),
            "recomputed_full_rho": full_rho,
            "exclusive_rho": exclusive_rho,
            "exclusive_same_sign": bool(np.sign(full_rho) == np.sign(exclusive_rho)) if np.isfinite(exclusive_rho) else None,
            "support_ge_0_5_rho": threshold_rho["0.5"],
            "support_ge_0_7_rho": threshold_rho["0.7"],
            "subsample_same_sign_fraction": float((np.sign(sampled) == np.sign(full_rho)).mean()),
            "subsample_rho_q025": float(np.quantile(sampled, 0.025)),
            "subsample_rho_q975": float(np.quantile(sampled, 0.975)),
        }
    )
trend_frame = pd.DataFrame(trend_audit)
trend_frame.to_csv(OUT / "QUALIFYING_PROGRAM_TREND_SENSITIVITY.csv", index=False)

coarse = composition.loc[composition.annotation_level.eq("cell_type_coarse")]
coarse = coarse.loc[coarse.group.isin(["R0", "R1", "R2"])]
coarse.sort_values(["root_id", "fraction"], ascending=[True, False]).to_csv(
    OUT / "ROOT_RAW_CELL_COMPOSITION.csv", index=False
)

summary = {
    "source": "P6 frozen breast T0; P8 independent signature scores",
    "method_change": False,
    "topology_change": False,
    "root_graphs_all_trees": bool(root_frame.tree.all()),
    "candidate_legal_all_edges": bool(root_frame.candidate_legal_fraction.eq(1.0).all()),
    "n_qualifying_progressions": int(len(trend_frame)),
    "n_qualifying_progressions_evaluable_without_shared_nodes": int(trend_frame.exclusive_rho.notna().sum()),
    "fraction_same_sign_without_shared_nodes": float(trend_frame.exclusive_same_sign.dropna().mean()),
    "fraction_same_sign_support_ge_0_5": float((np.sign(trend_frame.support_ge_0_5_rho.dropna()) == np.sign(trend_frame.loc[trend_frame.support_ge_0_5_rho.notna(), "recomputed_full_rho"])).mean()),
    "fraction_same_sign_support_ge_0_7": float((np.sign(trend_frame.support_ge_0_7_rho.dropna()) == np.sign(trend_frame.loc[trend_frame.support_ge_0_7_rho.notna(), "recomputed_full_rho"])).mean()),
    "n_evaluable_support_ge_0_5": int(trend_frame.support_ge_0_5_rho.notna().sum()),
    "n_evaluable_support_ge_0_7": int(trend_frame.support_ge_0_7_rho.notna().sum()),
    "fraction_subsample_sign_stability_ge_0_9": float(trend_frame.subsample_same_sign_fraction.ge(0.9).mean()),
    "reroot_min_rank_rho_by_root": reroot_frame.groupby("root_id").tau_rank_rho_after_reroot.min().to_dict(),
    "reroot_min_late_decile_jaccard_by_root": reroot_frame.groupby("root_id").late_decile_jaccard_after_reroot.min().to_dict(),
    "early_region_10pct_min_rank_rho_by_root": early_root_frame.loc[early_root_frame.early_quantile.eq(0.1)].groupby("root_id").tau_rank_rho_after_reroot.min().to_dict(),
    "early_region_10pct_min_late_decile_jaccard_by_root": early_root_frame.loc[early_root_frame.early_quantile.eq(0.1)].groupby("root_id").late_decile_jaccard_after_reroot.min().to_dict(),
    "n_structurally_shared_nodes": int(counts.gt(1).sum()),
    "limits": [
        "Adjacent-root rerooting tests local geometric sensitivity only; it does not validate root identity.",
        "80% subsamples are within one tissue section, not biological replicates or an independent assay.",
        "Excluding structural shared nodes is a support perturbation, not a rerun of the construction algorithm.",
        "These diagnostics cannot override preregistered P4, P9, or P12 decisions.",
    ],
}
(OUT / "SENSITIVITY_SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
