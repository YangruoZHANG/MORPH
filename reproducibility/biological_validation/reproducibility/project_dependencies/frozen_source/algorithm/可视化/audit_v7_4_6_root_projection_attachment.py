#!/usr/bin/env python3
"""Audit whether displayed root markers are attached to frozen components.

This is a visualization-only audit.  It never changes roots, components, MST
edges, Markov membership, compatibility, or BASE_ONLY.  It compares the current
raw-cell UMAP projection with a deterministic expression-PCA projection and
distinguishes the global weighted-anchor centroid from an exact in-component
anchor hub.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def source_matrix(adata, start: int, end: int):
    source = adata.layers["counts"] if "counts" in adata.layers else adata.X
    return source[start:end]


def expression_pca(project: Path, dataset: str, cache: Path, chunk_size: int = 12000):
    cache_file = cache / f"{dataset}_formal_node_expression_pca.csv"
    meta_file = cache / f"{dataset}_formal_node_expression_pca.json"
    if cache_file.exists() and meta_file.exists():
        return pd.read_csv(cache_file), json.loads(meta_file.read_text(encoding="utf-8"))

    bundle = project / "NicheForest_v7_4_6_all7_reproduction_bundle"
    data_dir = bundle / "data" / dataset
    domains = pd.read_csv(data_dir / "biological_node_domains.csv", usecols=["node_id", "node_name"])
    domains["node_name"] = domains.node_name.astype(str)
    node_name_to_id = dict(zip(domains.node_name, domains.node_id.astype(int)))
    mapping = pd.read_csv(data_dir / "cell_to_metacell.csv", usecols=["cell_name", "metacell_id"])
    mapping["cell_name"] = mapping.cell_name.astype(str)
    mapping["metacell_id"] = mapping.metacell_id.astype(str)
    cell_to_node = mapping.set_index("cell_name").metacell_id.map(node_name_to_id)
    if cell_to_node.isna().any():
        raise ValueError(f"{dataset}: formal cell-to-node mapping is incomplete")

    h5ad = bundle / "data" / "raw_h5ad" / f"{dataset}.h5ad"
    a = ad.read_h5ad(h5ad, backed="r")
    expression_source = "counts layer" if "counts" in a.layers else "X"
    try:
        obs = pd.Index(a.obs_names.astype(str))
        gids = cell_to_node.reindex(obs)
        if gids.isna().any() or len(gids) != a.n_obs:
            raise ValueError(f"{dataset}: h5ad cell universe does not exactly align")
        gids = gids.to_numpy(np.int64)
        n_nodes = len(domains)
        n_vars = a.n_vars
        sums = np.zeros((n_nodes, n_vars), dtype=np.float64)
        counts = np.zeros(n_nodes, dtype=np.int64)

        for start in range(0, a.n_obs, chunk_size):
            end = min(start + chunk_size, a.n_obs)
            x = source_matrix(a, start, end)
            if sparse.issparse(x):
                x = sparse.csr_matrix(x, dtype=np.float64)
                totals = np.asarray(x.sum(axis=1)).ravel()
                scale = np.divide(1.0e4, totals, out=np.zeros_like(totals), where=totals > 0)
                x = x.multiply(scale[:, None]).tocsr()
                x.data = np.log1p(x.data)
            else:
                x = np.asarray(x, dtype=np.float64)
                if np.nanmin(x) < 0:
                    raise ValueError(f"{dataset}: selected expression matrix contains negative values")
                totals = x.sum(axis=1)
                scale = np.divide(1.0e4, totals, out=np.zeros_like(totals), where=totals > 0)
                x = np.log1p(x * scale[:, None])
            chunk_gids = gids[start:end]
            membership = sparse.csr_matrix(
                (np.ones(end - start), (chunk_gids, np.arange(end - start))),
                shape=(n_nodes, end - start),
            )
            aggregated = membership @ x
            sums += aggregated.toarray() if sparse.issparse(aggregated) else np.asarray(aggregated)
            counts += np.bincount(chunk_gids, minlength=n_nodes)
    finally:
        a.file.close()

    if np.any(counts == 0):
        raise ValueError(f"{dataset}: formal nodes without cells in h5ad")
    means = sums / counts[:, None]
    variable = np.nanstd(means, axis=0) > 1e-10
    scaled = StandardScaler().fit_transform(means[:, variable])
    n_components = min(10, scaled.shape[0] - 1, scaled.shape[1])
    model = PCA(n_components=n_components, svd_solver="full")
    pcs = model.fit_transform(scaled)
    frame = pd.DataFrame({"node_id": domains.node_id.astype(int), "pca_1": pcs[:, 0], "pca_2": pcs[:, 1]})
    metadata = {
        "dataset": dataset,
        "cell_universe_exact": True,
        "n_cells": int(len(gids)),
        "n_nodes": int(n_nodes),
        "n_features_used": int(variable.sum()),
        "expression_source": expression_source,
        "normalization": "per-cell total=1e4; log1p; formal-node mean; feature z-score",
        "explained_variance_ratio_pc1": float(model.explained_variance_ratio_[0]),
        "explained_variance_ratio_pc2": float(model.explained_variance_ratio_[1]),
    }
    cache.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cache_file, index=False)
    meta_file.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return frame, metadata


def nearest_neighbor_scale(positions: dict[int, tuple[float, float]]) -> float:
    xy = np.asarray(list(positions.values()), dtype=float)
    if len(xy) < 2:
        return 1.0
    dist, _ = NearestNeighbors(n_neighbors=2).fit(xy).kneighbors(xy)
    value = float(np.median(dist[:, 1]))
    return value if value > 0 else 1.0


def point_segment_distance(point, a, b):
    point, a, b = map(lambda x: np.asarray(x, dtype=float), (point, a, b))
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 0:
        return float(np.linalg.norm(point - a))
    t = float(np.clip(np.dot(point - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(point - (a + t * ab)))


def distance_to_skeleton(point, edges, positions):
    distances = [
        point_segment_distance(point, positions[a], positions[b])
        for a, b in edges
        if a in positions and b in positions
    ]
    return min(distances) if distances else np.nan


def weighted_centroid(nodes, weights, positions):
    nodes = [int(n) for n in nodes if int(n) in positions]
    xy = np.asarray([positions[n] for n in nodes], dtype=float)
    w = np.asarray([weights.get(n, 0.0) for n in nodes], dtype=float)
    return np.average(xy, axis=0, weights=w) if w.sum() > 0 else xy.mean(axis=0)


def draw_panel(ax, positions, structure, component_nodes, in_component_anchors, weights, color,
               marker_mode, title, visual_module):
    all_xy = np.asarray(list(positions.values()), dtype=float)
    ax.scatter(all_xy[:, 0], all_xy[:, 1], s=3, c="#D5DAE1", alpha=0.36, linewidths=0, rasterized=True)
    comp_xy = np.asarray([positions[n] for n in component_nodes if n in positions])
    ax.scatter(comp_xy[:, 0], comp_xy[:, 1], s=4, c=color, alpha=0.12, linewidths=0, rasterized=True)
    anchor_xy = np.asarray([positions[n] for n in in_component_anchors if n in positions])
    ax.scatter(anchor_xy[:, 0], anchor_xy[:, 1], s=9, c=color, alpha=0.35, linewidths=0)
    segments = visual_module.collapse_degree_two_segments(structure["display_edges"])
    for a, b in segments:
        if a in positions and b in positions:
            ax.plot(*zip(positions[a], positions[b]), color=color, lw=1.8, alpha=0.95, solid_capstyle="round")
    hub = int(structure["display_paths"][0][0])
    if marker_mode == "global_centroid":
        all_anchor_nodes = [int(n) for n in structure["anchor_weight"] if int(n) in positions]
        marker = weighted_centroid(all_anchor_nodes, structure["anchor_weight"], positions)
        label = "global anchor centroid (old star)"
    else:
        marker = np.asarray(positions[hub])
        label = "exact in-component anchor hub"
    ax.scatter(marker[0], marker[1], marker="*", s=145, c=color, edgecolors="black", linewidths=0.8, zorder=8)
    ax.text(0.02, 0.02, label, transform=ax.transAxes, fontsize=7, color="#333333", va="bottom")
    focus = np.vstack([comp_xy, anchor_xy])
    x0, y0 = np.quantile(focus, 0.005, axis=0)
    x1, y1 = np.quantile(focus, 0.995, axis=0)
    dx, dy = max(x1 - x0, 1e-9), max(y1 - y0, 1e-9)
    ax.set_xlim(x0 - 0.08 * dx, x1 + 0.08 * dx)
    ax.set_ylim(y0 - 0.08 * dy, y1 + 0.08 * dy)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=9, loc="left", weight="semibold")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def main():
    project = Path(__file__).resolve().parents[2]
    output = project / "outputs" / "figures" / "v7_4_6_root_projection_attachment_audit"
    cache = output / "projection_cache"
    output.mkdir(parents=True, exist_ok=True)
    visual_path = project / "algorithm" / "可视化" / "visualize_v7_4_6_frozen_cluster_roots_breast_style.py"
    visual = load_module(visual_path, "frozen_visual")
    style, _ = visual.load_breast_style_module(project)
    selection = pd.read_csv(
        project / "outputs" / "figures" / "v7_4_6_frozen_cluster_roots_breast_style" / "MASTER_DISPLAYED_STRUCTURE_SELECTION.csv"
    )
    audit_rows = []
    pca_meta = []

    class Args:
        pass

    args = Args()
    for dataset in DATASETS:
        data = visual.prepare_dataset(project, dataset, style)
        pca_frame, metadata = expression_pca(project, dataset, cache)
        pca_meta.append(metadata)
        pca_centroids = data["centroids"][["node_id"]].merge(pca_frame, on="node_id", how="left", validate="one_to_one")
        umap_positions = visual.position_map(data["centroids"], "umap_x", "umap_y")
        pca_positions = visual.position_map(pca_centroids, "pca_1", "pca_2")
        umap_scale = nearest_neighbor_scale(umap_positions)
        pca_scale = nearest_neighbor_scale(pca_positions)
        roots = selection[selection.dataset == dataset].root_cluster.astype(str).tolist()
        colors = {r: style.ROOT_COLORS[i % len(style.ROOT_COLORS)] for i, r in enumerate(data["roots"])}
        fig, axes = plt.subplots(len(roots), 3, figsize=(12.2, 3.65 * len(roots)), squeeze=False)

        for row_i, root in enumerate(roots):
            selected_id = int(selection[(selection.dataset == dataset) & (selection.root_cluster.astype(str) == root)].component_id.iloc[0])
            structures, _, _ = visual.build_display_structures(data, root, 1, 4)
            structure = structures[0]
            if int(structure["component_id"]) != selected_id:
                raise ValueError(f"{dataset}/{root}: selected component mismatch")
            component_nodes = sorted(int(n) for n in structure["graph"].nodes)
            in_component_anchors = sorted(int(n) for n in structure["anchor_nodes"])
            hub = int(structure["display_paths"][0][0])
            segments = visual.collapse_degree_two_segments(structure["display_edges"])
            if hub not in component_nodes or hub not in in_component_anchors:
                raise ValueError(f"{dataset}/{root}: display hub is not an exact in-component anchor")

            for name, positions, scale in (("UMAP", umap_positions, umap_scale), ("PCA", pca_positions, pca_scale)):
                all_anchor_nodes = [int(n) for n in structure["anchor_weight"] if int(n) in positions]
                global_center = weighted_centroid(all_anchor_nodes, structure["anchor_weight"], positions)
                component_center = weighted_centroid(in_component_anchors, structure["anchor_weight"], positions)
                global_distance = distance_to_skeleton(global_center, segments, positions)
                component_distance = distance_to_skeleton(component_center, segments, positions)
                edge_lengths = [np.linalg.norm(np.asarray(positions[a]) - np.asarray(positions[b])) for a, b in structure["display_edges"]]
                audit_rows.append({
                    "dataset": dataset,
                    "root_cluster": root,
                    "component_id": selected_id,
                    "projection": name,
                    "n_component_nodes": len(component_nodes),
                    "n_root_anchors_total": len(structure["anchor_weight"]),
                    "n_exact_anchors_in_component": len(in_component_anchors),
                    "hub_node_id": hub,
                    "hub_is_exact_anchor": True,
                    "hub_is_in_component": True,
                    "global_anchor_centroid_to_skeleton": global_distance,
                    "global_anchor_centroid_to_skeleton_nn_units": global_distance / scale,
                    "component_anchor_centroid_to_skeleton_nn_units": component_distance / scale,
                    "median_display_edge_length_nn_units": float(np.median(edge_lengths) / scale),
                    "global_centroid_visually_detached_gt2nn": bool(global_distance / scale > 2.0),
                })

            color = colors[root]
            draw_panel(axes[row_i, 0], umap_positions, structure, component_nodes, in_component_anchors,
                       structure["anchor_weight"], color, "global_centroid", f"{root} | current UMAP marker", visual)
            draw_panel(axes[row_i, 1], umap_positions, structure, component_nodes, in_component_anchors,
                       structure["anchor_weight"], color, "hub", f"{root} | corrected UMAP marker", visual)
            draw_panel(axes[row_i, 2], pca_positions, structure, component_nodes, in_component_anchors,
                       structure["anchor_weight"], color, "hub", f"{root} | expression PCA", visual)

        fig.suptitle(
            f"{dataset} | root-marker attachment audit (same frozen component and MST)",
            fontsize=13, weight="semibold", y=0.995,
        )
        fig.text(
            0.5, 0.004,
            "Left: old global-anchor centroid may lie off-manifold. Middle/right: star is an exact anchor node inside the displayed component; topology is unchanged.",
            ha="center", va="bottom", fontsize=8, color="#4B5563",
        )
        fig.tight_layout(rect=[0.01, 0.025, 0.99, 0.975])
        base = output / f"{dataset}_root_projection_attachment_audit"
        fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
        fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
        plt.close(fig)

    audit = pd.DataFrame(audit_rows)
    audit.to_csv(output / "ROOT_PROJECTION_ATTACHMENT_AUDIT.csv", index=False)
    pd.DataFrame(pca_meta).to_csv(output / "PCA_PROJECTION_PROVENANCE.csv", index=False)
    summary = {
        "datasets": len(DATASETS),
        "displayed_structures": int(audit[["dataset", "root_cluster", "component_id"]].drop_duplicates().shape[0]),
        "all_displayed_components_contain_exact_root_anchors": bool(audit.hub_is_exact_anchor.all()),
        "all_display_hubs_are_component_nodes": bool(audit.hub_is_in_component.all()),
        "umap_old_global_centroid_detached_gt2nn": int(audit[(audit.projection == "UMAP") & audit.global_centroid_visually_detached_gt2nn].shape[0]),
        "pca_global_centroid_detached_gt2nn": int(audit[(audit.projection == "PCA") & audit.global_centroid_visually_detached_gt2nn].shape[0]),
        "method_changed": False,
        "recommended_marker": "exact in-component anchor display hub",
        "official_root_semantics": "weighted exact-anchor set; not a single point",
    }
    (output / "AUDIT_SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    main()
