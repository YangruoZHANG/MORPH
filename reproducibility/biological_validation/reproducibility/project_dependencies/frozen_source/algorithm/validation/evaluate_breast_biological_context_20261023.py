"""Describe published cell identity and tumor context on unchanged P6 trees."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/Manuscript_method_biology_alignment_20261022"
P6 = ROOT / "outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast"
P8 = ROOT / "outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation"
PROTOCOL = {
    "analysis": "Exploratory tumor-neighborhood association on fixed P6 metacells",
    "primary_radius_micrometers": 100,
    "sensitivity_radii_micrometers": [50, 200],
    "tumor_source_labels": ["Invasive_Tumor", "Prolif_Invasive_Tumor", "DCIS_1", "DCIS_2"],
    "sensitivity_source": "invasive tumor labels only; hybrid labels excluded throughout",
    "responses": "all 43 existing P8 primary curated/Hallmark scores",
    "adjustment": "rank-score ridge residualization; structural tau and tau^2, branch, spatial x/y/quadratics, own published type fractions, log cell count",
    "permutations": 999,
    "permutation_scheme": "within 3x3 root-specific spatial-quantile blocks",
    "multiple_testing": "BH across 129 root-program tests for the prespecified 100um all-tumor source",
    "evidence_scope": "same-section exploratory association, not tumor-induced lineage or a formal P6 relation call",
    "seed": 20261023,
    "topology_modified": False,
}


def bh(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    ranked = values[order] * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.empty(len(values))
    result[order] = np.clip(adjusted, 0, 1)
    return result


def safe_fraction(comp, names):
    return comp.reindex(columns=names, fill_value=0).sum(axis=1)


def main():
    (OUT / "TUMOR_CONTEXT_ANALYSIS_PROTOCOL.json").write_text(json.dumps(PROTOCOL, indent=2), encoding="utf-8")
    cells = pd.read_csv(OUT / "RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv", dtype={"cell_name": str})
    features = pd.read_csv(OUT / "ALL_METACELL_MARKER_PROGRAMS.csv").set_index("unit_id")
    composition = pd.read_csv(OUT / "METACELL_PUBLISHED_TYPE_FRACTIONS.csv").set_index("metacell_id").reindex(features.index).fillna(0)
    nodes = pd.read_csv(P6 / "phase_a/T0_STATE_NODE_ASSIGNMENTS.csv")
    edges = pd.read_csv(P6 / "phase_a/T0_FINE_TRAJECTORY_EDGES.csv")
    primary_ids = pd.read_csv(P8 / "P8_CONTINUOUS_PSEUDOTIME_FUNCTIONS.csv").score_id.unique()
    score_data = pd.read_csv(P8 / "P8_INDEPENDENT_SIGNATURE_SCORES.csv", usecols=["unit_id", "score_id", "score"])
    score_data = score_data.loc[score_data.score_id.isin(primary_ids)]
    scores = score_data.pivot(index="unit_id", columns="score_id", values="score")
    if len(scores.columns) != 43:
        raise AssertionError("Expected 43 fixed primary programs")

    type_groups = pd.DataFrame(index=composition.index)
    type_groups["T_cell"] = safe_fraction(composition, ["CD4+_T_Cells", "CD8+_T_Cells"])
    type_groups["B_cell"] = safe_fraction(composition, ["B_Cells"])
    type_groups["Myeloid_DC"] = safe_fraction(composition, ["Macrophages_1", "Macrophages_2", "IRF7+_DCs", "LAMP3+_DCs"])
    type_groups["Tumor_epithelial"] = safe_fraction(composition, PROTOCOL["tumor_source_labels"])
    type_groups["Stromal"] = safe_fraction(composition, ["Stromal"])
    type_groups["Endothelial"] = safe_fraction(composition, ["Endothelial"])
    type_groups["Myoepithelial"] = safe_fraction(composition, ["Myoepi_ACTA2+", "Myoepi_KRT15+"])
    type_groups["Other"] = 1 - type_groups.sum(axis=1)
    type_groups["dominant_type"] = type_groups.idxmax(axis=1)
    type_groups["dominant_fraction"] = type_groups.drop(columns="dominant_type").max(axis=1)
    type_groups.to_csv(OUT / "METACELL_PUBLISHED_BROAD_IDENTITY.csv")

    tree = cKDTree(cells[["spatial_x", "spatial_y"]].to_numpy(float))
    source_masks = {
        "all_tumor": cells.published_cell_type.isin(PROTOCOL["tumor_source_labels"]).to_numpy(),
        "invasive_only": cells.published_cell_type.isin(["Invasive_Tumor", "Prolif_Invasive_Tumor"]).to_numpy(),
    }
    exposure = features[["node_id", "spatial_x", "spatial_y", "n_cells"]].copy()
    for radius in (50, 100, 200):
        neighbors = tree.query_ball_point(features[["spatial_x", "spatial_y"]].to_numpy(float), r=radius, workers=1)
        exposure[f"n_neighbors_{radius}"] = [len(part) for part in neighbors]
        for source, mask in source_masks.items():
            exposure[f"{source}_{radius}"] = [float(mask[part].mean()) if part else np.nan for part in neighbors]
    tumor_points = cells.loc[source_masks["all_tumor"], ["spatial_x", "spatial_y"]].to_numpy(float)
    exposure["nearest_published_tumor_um"] = cKDTree(tumor_points).query(features[["spatial_x", "spatial_y"]].to_numpy(float))[0]
    exposure.to_csv(OUT / "METACELL_TUMOR_NEIGHBORHOOD.csv")

    rng = np.random.default_rng(PROTOCOL["seed"])
    associations = []
    for root_id, group in nodes.groupby("root_id", sort=True):
        units = group.unit_id.tolist()
        local = features.loc[units]
        xy = StandardScaler().fit_transform(local[["spatial_x", "spatial_y"]])
        tau = group.pseudotime.to_numpy(float)
        cov = np.column_stack([
            tau, tau**2, xy, xy[:, 0]**2, xy[:, 1]**2, xy[:, 0] * xy[:, 1],
            type_groups.loc[units, ["T_cell", "Myeloid_DC", "Tumor_epithelial", "Stromal"]].to_numpy(float),
            np.log1p(local.n_cells),
            pd.get_dummies(group.branch_id, drop_first=True).to_numpy(float),
        ])
        cov = StandardScaler().fit_transform(cov)
        response_values = scores.loc[units].to_numpy(float)
        for radius in (50, 100, 200):
            for source in source_masks:
                signal = exposure.loc[units, f"{source}_{radius}"].to_numpy(float)
                valid = np.isfinite(signal)
                if valid.sum() < 25:
                    raise AssertionError(f"Too few spatially observable nodes: {root_id} {radius}")
                cov_local = cov[valid]
                response = rankdata(response_values[valid], axis=0)
                residual_y = response - Ridge(alpha=1.0).fit(cov_local, response).predict(cov_local)
                residual_y -= residual_y.mean(axis=0)
                denominator_y = np.sqrt((residual_y**2).sum(axis=0))
                local_xy = local.loc[valid]
                spatial_blocks = np.asarray(pd.qcut(local_xy.spatial_x.rank(method="first"), q=3, labels=False)) * 3 + np.asarray(pd.qcut(local_xy.spatial_y.rank(method="first"), q=3, labels=False))
                strata = [np.flatnonzero(spatial_blocks == value) for value in np.unique(spatial_blocks)]
                permutation_index = np.tile(np.arange(valid.sum()), (999, 1))
                for iteration in range(999):
                    for indices in strata:
                        permutation_index[iteration, indices] = rng.permutation(indices)
                ranked = rankdata(signal[valid])
                residual_x = ranked - Ridge(alpha=1.0).fit(cov_local, ranked).predict(cov_local)
                residual_x -= residual_x.mean()
                denominator = np.sqrt(np.sum(residual_x**2)) * denominator_y
                observed = np.divide(residual_x @ residual_y, denominator, out=np.zeros(len(primary_ids)), where=denominator > 0)
                null = np.divide(residual_x[permutation_index] @ residual_y, denominator[None, :], out=np.zeros((999, len(primary_ids))), where=denominator[None, :] > 0)
                p = (1 + (np.abs(null) >= np.abs(observed)[None, :]).sum(axis=0)) / 1000
                for j, score_id in enumerate(scores.columns):
                    associations.append({
                        "root_id": root_id, "score_id": score_id, "radius_um": radius,
                        "source_definition": source, "n_metacells": int(valid.sum()),
                        "n_no_local_cells_excluded": int((~valid).sum()),
                        "partial_rank_rho": float(observed[j]), "spatial_block_permutation_p": float(p[j]),
                        "mean_tumor_neighbor_fraction": float(np.nanmean(signal)),
                    })
    association = pd.DataFrame(associations)
    association["primary_analysis"] = association.radius_um.eq(100) & association.source_definition.eq("all_tumor")
    association["primary_BH_q"] = np.nan
    use = association.primary_analysis
    association.loc[use, "primary_BH_q"] = bh(association.loc[use, "spatial_block_permutation_p"])
    association.to_csv(OUT / "TUMOR_CONTEXT_PROGRAM_ASSOCIATIONS.csv", index=False)

    edge_rows = []
    for name, edge_path in {
        "P6_state_constrained": P6 / "phase_a/T0_FINE_TRAJECTORY_EDGES.csv",
        "root_conditioned_MSF": P6 / "phase_a/current_root_conditioned_msf/T0_FINE_TRAJECTORY_EDGES.csv",
    }.items():
        source_edges = pd.read_csv(edge_path)
        for root_id, group in source_edges.groupby("root_id"):
            left = pd.Index([f"MC{i:04d}" for i in group.source.astype(int)])
            right = pd.Index([f"MC{i:04d}" for i in group.target.astype(int)])
            fractions = composition.to_numpy(float)
            ii, jj = composition.index.get_indexer(left), composition.index.get_indexer(right)
            tv = 0.5 * np.abs(fractions[ii] - fractions[jj]).sum(axis=1)
            li, ri = type_groups.loc[left].reset_index(drop=True), type_groups.loc[right].reset_index(drop=True)
            reliable = li.dominant_fraction.ge(0.6) & ri.dominant_fraction.ge(0.6) & li.dominant_type.ne("Other") & ri.dominant_type.ne("Other")
            crossing = reliable & li.dominant_type.ne(ri.dominant_type)
            edge_rows.append({"method": name, "root_id": root_id, "n_edges": len(group), "median_cell_composition_TV": float(np.median(tv)), "mean_cell_composition_TV": float(tv.mean()), "n_high_confidence_identity_pairs": int(reliable.sum()), "n_high_confidence_cross_identity_edges": int(crossing.sum())})
    pd.DataFrame(edge_rows).to_csv(OUT / "MATCHED_ROOT_MSF_CELL_IDENTITY_AUDIT.csv", index=False)

    # Contract only connected state regions of the final fine tree. Contracting
    # disconnected occurrences of a logical state would lose true fine topology.
    component_nodes, component_edges = [], []
    for root_id, group in nodes.groupby("root_id", sort=True):
        ee = edges.loc[edges.root_id.eq(root_id)]
        g = nx.Graph()
        g.add_nodes_from(group.node_id.astype(int))
        g.add_edges_from(ee[["source", "target"]].to_numpy(int))
        mapping = {}
        for state_id, state_rows in group.groupby("state_id", sort=True):
            components = sorted(nx.connected_components(g.subgraph(state_rows.node_id.astype(int))), key=min)
            for i, comp in enumerate(components):
                component_id = f"{root_id}::{state_id}::c{i}"
                mapping.update({int(node): component_id for node in comp})
                nn = group.loc[group.node_id.isin(comp)]
                component_nodes.append({"root_id": root_id, "component_state_id": component_id, "logical_state_id": state_id, "n_metacells": len(comp), "median_pseudotime": float(nn.pseudotime.median()), "member_node_ids": ";".join(map(str, sorted(comp)))})
        root_node = int(group.loc[group.is_root.astype(str).str.lower().eq("true")].iloc[0].node_id)
        distance = nx.single_source_shortest_path_length(g, root_node)
        for row in ee.itertuples(index=False):
            a, b = int(row.source), int(row.target)
            if mapping[a] == mapping[b]:
                continue
            if distance[a] > distance[b]:
                a, b = b, a
            component_edges.append({"root_id": root_id, "source_component": mapping[a], "target_component": mapping[b], "support_source_node": a, "support_target_node": b, "edge_cost": row.edge_cost, "connector_only": row.connector_only})
        q = nx.Graph()
        q.add_nodes_from(set(mapping.values()))
        q.add_edges_from((row["source_component"], row["target_component"]) for row in component_edges if row["root_id"] == root_id)
        if not nx.is_tree(q):
            raise AssertionError("Connected-component contraction must preserve the tree")
    pd.DataFrame(component_nodes).to_csv(OUT / "CONNECTED_STATE_COMPONENT_NODES.csv", index=False)
    pd.DataFrame(component_edges).to_csv(OUT / "CONNECTED_STATE_COMPONENT_EDGES.csv", index=False)

    # Descriptive early/middle/late stages retain the full fixed node support.
    stage_summaries = []
    for (root_id, branch_id), group in nodes.groupby(["root_id", "branch_id"], sort=True):
        group = group.sort_values(["pseudotime", "node_id"]).copy()
        group["stage"] = np.asarray(["early", "middle", "late"])[np.minimum(np.arange(len(group)) * 3 // len(group), 2)]
        for stage, part in group.groupby("stage", sort=False):
            units = part.unit_id
            record = {"root_id": root_id, "branch_id": branch_id, "stage": stage, "n_metacells": len(part), "tau_min": part.pseudotime.min(), "tau_max": part.pseudotime.max(), "tumor_neighbor_fraction_100um": exposure.loc[units, "all_tumor_100"].mean()}
            for col in features.columns:
                if col.startswith(("identity::", "state::")):
                    record[col] = features.loc[units, col].mean()
            for col in scores:
                record[f"P8::{col}"] = scores.loc[units, col].mean()
            stage_summaries.append(record)
    pd.DataFrame(stage_summaries).to_csv(OUT / "BRANCH_STAGE_PROGRAM_AND_TUMOR_CONTEXT.csv", index=False)

    primary = association.loc[association.primary_analysis].copy()
    summary = {
        "primary_q_le_0_1_n": int(primary.primary_BH_q.le(0.1).sum()),
        "primary_q_le_0_1_abs_rho_ge_0_2_n": int((primary.primary_BH_q.le(0.1) & primary.partial_rank_rho.abs().ge(0.2)).sum()),
        "n_connected_state_components": len(component_nodes), "n_component_edges": len(component_edges),
        "original_logical_states": int(nodes[["root_id", "state_id"]].drop_duplicates().shape[0]),
        "tumor_exposure_by_root": nodes.merge(exposure.reset_index(), on=["unit_id", "node_id"]).groupby("root_id").all_tumor_100.agg(["mean", "median"]).to_dict(),
        "topology_changed": False,
    }
    (OUT / "BIOLOGICAL_CONTEXT_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(primary.sort_values(["primary_BH_q", "partial_rank_rho"]).head(15).to_string(index=False), flush=True)
    print(pd.DataFrame(edge_rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
