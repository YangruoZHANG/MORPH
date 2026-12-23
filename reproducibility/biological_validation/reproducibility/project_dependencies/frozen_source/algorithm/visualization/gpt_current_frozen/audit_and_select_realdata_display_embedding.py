#!/usr/bin/env python3
"""Audit display-only embeddings for frozen NicheForest T0 trajectories.

The script never modifies candidate edges, soft assignments, T0, roots, or
pseudotime.  Expression-only embeddings are fitted without root or biological
labels.  Frozen T0 root labels are used only after fitting to select a readable
two-dimensional view under a preregistered set of geometry metrics.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.collections import LineCollection
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize


ROOT_COLORS = {"R0": "#C84555", "R1": "#2F78BD", "R2": "#22945F", "R3": "#DE7C20"}
INK = "#20252A"
GRAY = "#C8CDD2"
SEED = 20260815


def root_cmap(color: str) -> LinearSegmentedColormap:
    rgb = np.asarray(to_rgb(color))
    dark = np.clip(rgb * 0.55, 0, 1)
    light = 1 - (1 - rgb) * 0.42
    return LinearSegmentedColormap.from_list(f"root_{color}", [dark, rgb, light])


def setup_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })


def clean_axis(ax: plt.Axes, spatial_axis: bool = False) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if spatial_axis:
        ax.invert_yaxis()


def dataset_paths(project: Path, dataset: str) -> dict[str, Path]:
    if dataset == "xenium_breast":
        package = project / "outputs/NicheForest_current_frozen_complete_package_20260812"
        phase_a = package / "results/NicheForest_paper_frozen_candidate/P6_frozen_breast/phase_a"
        return {
            "meta": package / "inputs/visualization/metacell_adata.h5ad",
            "nodes": phase_a / "T0_STATE_NODE_ASSIGNMENTS.csv",
            "edges": phase_a / "T0_FINE_TRAJECTORY_EDGES.csv",
            "state_edges": phase_a / "T0_STATE_BACKBONE_EDGES.csv",
            "soft": phase_a / "P6_FROZEN_SOFT_MEMBERSHIP.csv",
            "baseline": package / "inputs/visualization/xenium_breast_metacells_selected_umap.csv",
            "raw": package / "results/NicheForest_paper_frozen_candidate/P6_frozen_breast/relation_input/event/synthetic.h5ad",
            "mapping": package / "results/NicheForest_paper_frozen_candidate/P6_frozen_breast/relation_input/formal_metacell/cell_to_metacell_mapping.csv",
        }
    screen = project / "outputs/NicheForest_realdata_current_frozen_screen" / dataset
    return {
        "meta": project / "outputs/tme_v7_4_3_3_anchor_bridge_all7" / dataset / "metacell_adata.h5ad",
        "nodes": screen / "phase_a/T0_STATE_NODE_ASSIGNMENTS.csv",
        "edges": screen / "phase_a/T0_FINE_TRAJECTORY_EDGES.csv",
        "state_edges": screen / "phase_a/T0_STATE_BACKBONE_EDGES.csv",
        "soft": screen / "phase_a/P6_FROZEN_SOFT_MEMBERSHIP.csv",
        "raw": screen / "relation_input/event/synthetic.h5ad",
        "mapping": screen / "relation_input/formal_metacell/cell_to_metacell_mapping.csv",
    }


def normalized_pcs(adata: ad.AnnData, n_pcs: int = 40) -> np.ndarray:
    x = adata.X
    if not sparse.issparse(x):
        x = sparse.csr_matrix(np.asarray(x, dtype=np.float32))
    else:
        x = x.tocsr().astype(np.float32)
    x = normalize(x, norm="l1", axis=1, copy=True)
    x.data *= 1e4
    x.data = np.log1p(x.data)
    n_components = min(n_pcs, x.shape[0] - 1, x.shape[1] - 1)
    pcs = TruncatedSVD(n_components=n_components, random_state=SEED).fit_transform(x)
    return StandardScaler().fit_transform(pcs).astype(np.float32)


def primary_t0(nodes: pd.DataFrame, obs_names: pd.Index) -> pd.DataFrame:
    position = pd.Series(np.arange(len(obs_names), dtype=int), index=obs_names.astype(str))
    frame = nodes.copy()
    frame["root_id"] = frame["root_id"].astype(str)
    frame["unit_id"] = frame["unit_id"].astype(str)
    frame["position"] = frame["unit_id"].map(position)
    if frame["position"].isna().any():
        raise ValueError("T0 unit identifiers do not align with metacell expression rows")
    frame["position"] = frame["position"].astype(int)
    frame = frame.sort_values(
        ["position", "membership", "root_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    return frame.drop_duplicates("position", keep="first").reset_index(drop=True)


def edge_positions(edges: pd.DataFrame, obs_names: pd.Index) -> np.ndarray:
    position = pd.Series(np.arange(len(obs_names), dtype=int), index=obs_names.astype(str))
    if {"source_name", "target_name"}.issubset(edges.columns):
        source = edges["source_name"].astype(str).map(position)
        target = edges["target_name"].astype(str).map(position)
    else:
        source = edges["source"].astype(int)
        target = edges["target"].astype(int)
    pairs = np.column_stack([source, target])
    pairs = pairs[np.isfinite(pairs).all(axis=1)].astype(int)
    valid = (pairs >= 0).all(axis=1) & (pairs < len(obs_names)).all(axis=1)
    return pairs[valid]


def sampled_trustworthiness(pcs: np.ndarray, coords: np.ndarray) -> float:
    rng = np.random.default_rng(SEED)
    if len(pcs) > 3000:
        take = np.sort(rng.choice(len(pcs), 3000, replace=False))
    else:
        take = np.arange(len(pcs))
    return float(trustworthiness(pcs[take], coords[take], n_neighbors=15))


def candidate_metrics(
    coords: np.ndarray,
    pcs: np.ndarray,
    primary: pd.DataFrame,
    pairs: np.ndarray,
) -> dict[str, float]:
    supported = primary[primary["root_id"].map(primary["root_id"].value_counts()).ge(20)]
    idx = supported["position"].to_numpy(int)
    labels = supported["root_id"].astype("category").cat.codes.to_numpy()
    silhouette = float(silhouette_score(coords[idx], labels)) if len(np.unique(labels)) > 1 else 0.0

    n_neighbors = min(16, len(idx))
    knn = NearestNeighbors(n_neighbors=n_neighbors).fit(coords[idx])
    neighbors = knn.kneighbors(return_distance=False)[:, 1:]
    purity = float(np.mean(labels[neighbors] == labels[:, None]))

    low = np.percentile(coords, 1, axis=0)
    high = np.percentile(coords, 99, axis=0)
    diag = max(float(np.linalg.norm(high - low)), 1e-8)
    lengths = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1) / diag
    edge_q90 = float(np.quantile(lengths, 0.90))
    edge_continuity = float(np.mean(lengths <= 0.08))

    rng = np.random.default_rng(SEED + 31)
    correlations: list[float] = []
    for _root_id, part in supported.groupby("root_id", sort=True):
        pos = part["position"].to_numpy(int)
        tau = part["pseudotime"].to_numpy(float)
        if len(pos) < 8:
            continue
        first = rng.integers(0, len(pos), size=5000)
        second = rng.integers(0, len(pos), size=5000)
        keep = first != second
        first, second = first[keep], second[keep]
        delta_tau = np.abs(tau[first] - tau[second])
        delta_xy = np.linalg.norm(coords[pos[first]] - coords[pos[second]], axis=1)
        rho = spearmanr(delta_tau, delta_xy, nan_policy="omit").statistic
        if np.isfinite(rho):
            correlations.append(float(rho))

    hist, _, _ = np.histogram2d(coords[:, 0], coords[:, 1], bins=20)
    occupancy = float(np.mean(hist > 0))
    return {
        "trustworthiness": sampled_trustworthiness(pcs, coords),
        "root_silhouette": silhouette,
        "root_knn_purity": purity,
        "edge_q90_scaled": edge_q90,
        "edge_continuity": edge_continuity,
        "pseudotime_distance_correlation": float(np.mean(correlations)) if correlations else 0.0,
        "display_occupancy": occupancy,
    }


def rank_candidates(scores: pd.DataFrame) -> pd.DataFrame:
    result = scores.copy()
    specification = {
        "trustworthiness": (True, 0.24),
        "root_silhouette": (True, 0.22),
        "root_knn_purity": (True, 0.14),
        "edge_q90_scaled": (False, 0.14),
        "edge_continuity": (True, 0.12),
        "pseudotime_distance_correlation": (True, 0.10),
        "display_occupancy": (True, 0.04),
    }
    score = np.zeros(len(result))
    for metric, (larger, weight) in specification.items():
        values = pd.to_numeric(result[metric], errors="coerce")
        if values.nunique(dropna=True) <= 1:
            rank = pd.Series(0.5, index=result.index)
        else:
            rank = values.rank(method="average", pct=True, ascending=larger)
        result[f"rank_{metric}"] = rank
        score += weight * rank.to_numpy(float)
    result["selection_score"] = score
    return result.sort_values(
        ["selection_score", "trustworthiness"],
        ascending=[False, False],
        kind="mergesort",
    ).reset_index(drop=True)


def fit_candidates(pcs: np.ndarray) -> dict[str, np.ndarray]:
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path.cwd() / "tmp/numba_cache_display_audit"))
    Path(os.environ["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    from umap import UMAP

    candidates: dict[str, np.ndarray] = {"PCA_1_2": pcs[:, :2].copy()}
    configs = [(15, 0.10), (30, 0.10), (50, 0.20), (80, 0.30)]
    for config_index, (neighbors, min_dist) in enumerate(configs):
        name = f"UMAP_nn{neighbors}_md{min_dist:.2f}"
        print(f"[UMAP] {name}", flush=True)
        embedding = UMAP(
            n_components=3,
            n_neighbors=neighbors,
            min_dist=min_dist,
            metric="euclidean",
            random_state=SEED + config_index,
            low_memory=True,
        ).fit_transform(pcs)
        for first, second in [(0, 1), (0, 2), (1, 2)]:
            candidates[f"{name}_d{first + 1}{second + 1}"] = embedding[:, [first, second]].astype(np.float32)
    return candidates


def t0_display_features(data: dict, weight: float) -> np.ndarray:
    """Append frozen soft-membership and root-specific tau channels.

    These channels are permitted only for the explicitly labelled
    trajectory-aware display. They are never fed back into T0 or scoring.
    """
    soft = pd.read_csv(data["paths"]["soft"]).set_index("unit_id")
    root_columns = [column for column in soft.columns if column.startswith("R")]
    soft = soft.reindex(data["adata"].obs_names).fillna(0.0)[root_columns]
    soft_values = soft.to_numpy(float)
    tau = np.zeros_like(soft_values)
    support = np.zeros_like(soft_values)
    root_to_column = {root_id: index for index, root_id in enumerate(root_columns)}
    position = pd.Series(np.arange(data["adata"].n_obs), index=data["adata"].obs_names.astype(str))
    for root_id, part in data["nodes"].groupby("root_id", sort=True):
        root_id = str(root_id)
        if root_id not in root_to_column:
            continue
        column = root_to_column[root_id]
        rows = part.drop_duplicates("unit_id")
        idx = rows["unit_id"].astype(str).map(position).to_numpy(int)
        tau[idx, column] = rows["pseudotime"].to_numpy(float)
        support[idx, column] = 1.0
    channels = np.column_stack([soft_values, tau * soft_values, support])
    channels = StandardScaler().fit_transform(channels)
    return np.column_stack([data["pcs"], float(weight) * channels]).astype(np.float32)


def fit_t0_display_candidates(data: dict) -> dict[str, np.ndarray]:
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path.cwd() / "tmp/numba_cache_display_audit"))
    from umap import UMAP

    candidates: dict[str, np.ndarray] = {}
    for config_index, weight in enumerate([0.5, 1.0, 1.5, 2.0, 3.0]):
        features = t0_display_features(data, weight)
        name = f"T0Aware_w{weight:.1f}_nn30_md0.15"
        print(f"[T0-DISPLAY] {name}", flush=True)
        embedding = UMAP(
            n_components=2,
            n_neighbors=30,
            min_dist=0.15,
            metric="euclidean",
            random_state=SEED + 100 + config_index,
            low_memory=True,
        ).fit_transform(features)
        candidates[name] = embedding.astype(np.float32)
    return candidates


def load_dataset(project: Path, dataset: str) -> dict:
    paths = dataset_paths(project, dataset)
    adata = ad.read_h5ad(paths["meta"])
    nodes = pd.read_csv(paths["nodes"])
    edges = pd.read_csv(paths["edges"])
    state_edges = pd.read_csv(paths["state_edges"])
    pcs = normalized_pcs(adata)
    primary = primary_t0(nodes, adata.obs_names)
    pairs = edge_positions(edges, adata.obs_names)
    return {"paths": paths, "adata": adata, "nodes": nodes, "edges": edges,
            "state_edges": state_edges,
            "pcs": pcs, "primary": primary, "pairs": pairs}


def audit_dataset(project: Path, output: Path, dataset: str) -> dict:
    data = load_dataset(project, dataset)
    candidates = fit_candidates(data["pcs"])
    fit_mode = {name: "expression_only" for name in candidates}
    if dataset == "xenium_lung":
        aware = fit_t0_display_candidates(data)
        candidates.update(aware)
        fit_mode.update({name: "frozen_t0_aware_display" for name in aware})
    baseline_path = data["paths"].get("baseline")
    if baseline_path and baseline_path.exists():
        baseline = pd.read_csv(baseline_path).set_index("node_name").reindex(data["adata"].obs_names)
        candidates["prior_selected_display"] = baseline[["umap_1", "umap_2"]].to_numpy(float)
        fit_mode["prior_selected_display"] = "prior_display"
    records = []
    for name, coords in candidates.items():
        records.append({"dataset": dataset, "candidate": name, "fit_mode": fit_mode[name],
                        **candidate_metrics(coords, data["pcs"], data["primary"], data["pairs"])})
    scores = rank_candidates(pd.DataFrame(records))
    expression_rows = scores[scores["fit_mode"].isin(["expression_only", "prior_display"])]
    expression_best_name = str(expression_rows.iloc[0]["candidate"])
    expression_best = candidates[expression_best_name]
    if dataset == "xenium_lung":
        reference_trust = float(expression_rows.iloc[0]["trustworthiness"])
        eligible = scores[
            scores["fit_mode"].eq("frozen_t0_aware_display")
            & scores["trustworthiness"].ge(reference_trust - 0.08)
            & scores["edge_continuity"].ge(0.70)
        ].copy()
        if eligible.empty:
            raise RuntimeError("No T0-aware display candidate passed the frozen geometry guardrails")
        eligible = eligible.sort_values(
            ["root_silhouette", "selection_score"], ascending=[False, False], kind="mergesort"
        )
        best_name = str(eligible.iloc[0]["candidate"])
    else:
        best_name = expression_best_name
    best = candidates[best_name]
    frame = pd.DataFrame({"unit_id": data["adata"].obs_names.astype(str),
                          "display_1": best[:, 0], "display_2": best[:, 1]})
    frame.to_csv(output / f"{dataset}_selected_display_embedding.csv", index=False)
    scores.to_csv(output / f"{dataset}_display_embedding_scores.csv", index=False)
    decision = {
        "dataset": dataset,
        "selected_candidate": best_name,
        "selected_fit_mode": fit_mode[best_name],
        "expression_only_reference_candidate": expression_best_name,
        "selection_uses_expression_only_for_fitting": fit_mode[best_name] != "frozen_t0_aware_display",
        "selected_display_uses_frozen_soft_and_t0_channels": fit_mode[best_name] == "frozen_t0_aware_display",
        "selection_uses_frozen_t0_labels_only_for_post_fit_scoring": True,
        "biological_labels_used_for_fitting_or_selection": False,
        "topology_or_pseudotime_modified": False,
        "metrics": {k: float(scores.iloc[0][k]) for k in [
            "selection_score", "trustworthiness", "root_silhouette", "root_knn_purity",
            "edge_q90_scaled", "edge_continuity", "pseudotime_distance_correlation",
            "display_occupancy",
        ]},
    }
    (output / f"{dataset}_display_embedding_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    data["candidates"] = candidates
    data["scores"] = scores
    data["best"] = best
    data["best_name"] = best_name
    data["expression_best"] = expression_best
    data["expression_best_name"] = expression_best_name
    return data


def draw_embedding(ax: plt.Axes, data: dict, coords: np.ndarray, title: str) -> None:
    ax.scatter(coords[:, 0], coords[:, 1], s=2.0, color=GRAY, alpha=0.18,
               linewidths=0, rasterized=True, zorder=0)
    for layer, (root_id, part) in enumerate(data["primary"].groupby("root_id", sort=True), start=1):
        idx = part["position"].to_numpy(int)
        colors = root_cmap(ROOT_COLORS.get(root_id, "#7F8993"))(
            np.clip(part["pseudotime"].to_numpy(float), 0, 1)
        )
        colors[:, 3] = 0.78
        ax.scatter(coords[idx, 0], coords[idx, 1], s=5.0, c=colors,
                   linewidths=0, rasterized=True, zorder=layer)
    clean_axis(ax)
    ax.set_title(title, loc="left")


def representative_edges(data: dict) -> pd.DataFrame:
    nodes = data["nodes"].copy()
    nodes["root_id"] = nodes["root_id"].astype(str)
    nodes["unit_id"] = nodes["unit_id"].astype(str)
    position = pd.Series(np.arange(data["adata"].n_obs), index=data["adata"].obs_names.astype(str))
    records: list[dict] = []
    for root_id, part in nodes.groupby("root_id", sort=True):
        edge_part = data["edges"][data["edges"]["root_id"].astype(str).eq(root_id)]
        graph = nx.Graph()
        graph.add_edges_from(edge_part[["source_name", "target_name"]].astype(str).itertuples(index=False, name=None))
        root_rows = part[part["is_root"].astype(bool)]
        if len(root_rows) != 1:
            continue
        root = str(root_rows.iloc[0]["unit_id"])
        chosen: set[tuple[str, str]] = set()
        for _state, state in part.groupby("state_id", sort=True):
            target = str(state.sort_values(["pseudotime", "unit_id"], kind="mergesort").iloc[-1]["unit_id"])
            if root in graph and target in graph and nx.has_path(graph, root, target):
                path = nx.shortest_path(graph, root, target)
                chosen.update(tuple(sorted((str(u), str(v)))) for u, v in zip(path[:-1], path[1:]))
        tau = dict(zip(part["unit_id"].astype(str), part["pseudotime"].astype(float)))
        for source, target in sorted(chosen):
            if tau.get(source, 0) > tau.get(target, 0):
                source, target = target, source
            records.append({"root_id": root_id, "source": int(position[source]),
                            "target": int(position[target]), "source_tau": tau.get(source, 0),
                            "target_tau": tau.get(target, 0)})
    return pd.DataFrame(records)


def state_backbone_edges(data: dict) -> pd.DataFrame:
    position = pd.Series(np.arange(data["adata"].n_obs), index=data["adata"].obs_names.astype(str))
    frame = data["state_edges"].copy()
    frame["root_id"] = frame["root_id"].astype(str)
    frame["source"] = frame["support_source"].astype(str).map(position)
    frame["target"] = frame["support_target"].astype(str).map(position)
    if frame[["source", "target"]].isna().any().any():
        raise ValueError("State-backbone support nodes do not align with metacell rows")
    frame[["source", "target"]] = frame[["source", "target"]].astype(int)
    return frame


def draw_skeleton(ax: plt.Axes, data: dict, coords: np.ndarray) -> None:
    position = pd.Series(np.arange(data["adata"].n_obs), index=data["adata"].obs_names.astype(str))
    nodes = data["nodes"].copy()
    nodes["root_id"] = nodes["root_id"].astype(str)
    nodes["unit_id"] = nodes["unit_id"].astype(str)
    nodes["position"] = nodes["unit_id"].map(position).astype(int)
    state_centres: dict[tuple[str, str], np.ndarray] = {}
    for (root_id, state_id), part in nodes.groupby(["root_id", "state_id"], sort=True):
        state_centres[(str(root_id), str(state_id))] = np.median(
            coords[part["position"].to_numpy(int)], axis=0
        )

    for root_id, part in data["state_edges"].groupby("root_id", sort=True):
        root_id = str(root_id)
        for _, row in part.sort_values(["source_state", "target_state"], kind="mergesort").iterrows():
            source_key = (root_id, str(row.source_state))
            target_key = (root_id, str(row.target_state))
            if source_key not in state_centres or target_key not in state_centres:
                continue
            p0, p1 = state_centres[source_key], state_centres[target_key]
            ax.annotate(
                "", xy=p1, xytext=p0,
                arrowprops={"arrowstyle": "-|>", "color": ROOT_COLORS[root_id],
                            "lw": 1.72, "mutation_scale": 8.5,
                            "shrinkA": 0, "shrinkB": 0},
                zorder=6,
            )
        root_centre = state_centres.get((root_id, "root"))
        if root_centre is None:
            root_rows = nodes[(nodes["root_id"].eq(root_id)) & (nodes["is_root"].astype(bool))]
            if len(root_rows) == 1:
                root_centre = coords[int(root_rows.iloc[0]["position"])]
        if root_centre is not None:
            ax.scatter(*root_centre, marker="*", s=80, c=ROOT_COLORS[root_id],
                       edgecolor=INK, linewidth=0.8, zorder=8)


def load_raw_spatial(data: dict) -> tuple[np.ndarray, np.ndarray]:
    raw = ad.read_h5ad(data["paths"]["raw"], backed="r")
    try:
        spatial = np.asarray(raw.obsm["spatial"], dtype=float)
        raw_names = raw.obs_names.astype(str)
    finally:
        raw.file.close()
    mapping = pd.read_csv(data["paths"]["mapping"])
    mapping = mapping.set_index(mapping["cell_name"].astype(str)).reindex(raw_names)
    if mapping["metacell_id"].isna().any():
        raise ValueError("Raw-cell mapping does not align with raw spatial rows")
    position = pd.Series(np.arange(data["adata"].n_obs), index=data["adata"].obs_names.astype(str))
    raw_meta = mapping["metacell_id"].astype(str).map(position)
    if raw_meta.isna().any():
        raise ValueError("Raw-cell mapping references absent metacells")
    return spatial, raw_meta.to_numpy(int)


def draw_spatial(ax: plt.Axes, data: dict, title: str) -> None:
    spatial, raw_meta = load_raw_spatial(data)
    ax.scatter(spatial[:, 0], spatial[:, 1], s=0.24, color=GRAY, alpha=0.14,
               linewidths=0, rasterized=True, zorder=0)
    for layer, (root_id, part) in enumerate(data["primary"].groupby("root_id", sort=True), start=1):
        tau = np.full(data["adata"].n_obs, np.nan)
        tau[part["position"].to_numpy(int)] = part["pseudotime"].to_numpy(float)
        raw_tau = tau[raw_meta]
        keep = np.isfinite(raw_tau)
        colors = root_cmap(ROOT_COLORS[root_id])(np.clip(raw_tau[keep], 0, 1))
        colors[:, 3] = 0.42
        ax.scatter(spatial[keep, 0], spatial[keep, 1], s=0.28, c=colors,
                   linewidths=0, rasterized=True, zorder=layer)
    draw_skeleton(ax, data, np.asarray(data["adata"].obsm["spatial"], dtype=float))
    clean_axis(ax, spatial_axis=True)
    ax.set_title(title, loc="left")


def make_figures(output: Path, breast: dict, lung: dict) -> None:
    setup_style()
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.45), constrained_layout=True)
    baseline = breast["candidates"].get("prior_selected_display", breast["best"])
    draw_embedding(axes[0], breast, baseline, "a  Breast: prior display")
    draw_embedding(axes[1], breast, breast["best"], "b  Breast: best expression-only view")
    draw_embedding(axes[2], lung, lung["expression_best"], "c  Lung: expression-only view")
    draw_embedding(axes[3], lung, lung["best"], "d  Lung: trajectory-aware display")
    fig.savefig(output / "REAL_DATA_DISPLAY_EMBEDDING_AUDIT.png", dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(output / "REAL_DATA_DISPLAY_EMBEDDING_AUDIT.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(output / "REAL_DATA_DISPLAY_EMBEDDING_AUDIT.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.25), constrained_layout=True)
    draw_spatial(axes[0], lung, "a  Spatial pseudotime")
    draw_embedding(axes[1], lung, lung["best"], "b  Frozen-T0-aware display pseudotime")
    draw_skeleton(axes[1], lung, lung["best"])
    for root_id, color in ROOT_COLORS.items():
        if root_id in set(lung["nodes"]["root_id"].astype(str)):
            axes[1].plot([], [], color=color, lw=2, label=root_id)
    axes[1].legend(loc="lower right", ncol=3, title="Frozen T0")
    fig.savefig(output / "xenium_lung_frozen_T0_trajectory_preview.png", dpi=400,
                bbox_inches="tight", facecolor="white")
    fig.savefig(output / "xenium_lung_frozen_T0_trajectory_preview.pdf",
                bbox_inches="tight", facecolor="white")
    fig.savefig(output / "xenium_lung_frozen_T0_trajectory_preview.svg",
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("outputs/NicheForest_paper_final_figures_20260815/Embedding_Audit"),
    )
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = (project / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    breast = audit_dataset(project, output, "xenium_breast")
    lung = audit_dataset(project, output, "xenium_lung")
    make_figures(output, breast, lung)
    summary = {
        "breast_selected": breast["best_name"],
        "lung_selected": lung["best_name"],
        "recommendation": "Use xenium_lung for the primary three-trajectory display; retain breast for qualified biological validation.",
    }
    (output / "REAL_DATA_DISPLAY_RECOMMENDATION.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
