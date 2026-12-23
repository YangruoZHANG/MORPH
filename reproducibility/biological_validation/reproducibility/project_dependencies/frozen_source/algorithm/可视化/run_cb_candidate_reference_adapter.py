#!/usr/bin/env python
"""Run the original CB candidate renderer on modern truth-first trees.

Only two display adapters are applied: use the selected graph-aware UMAP and
contract thousands of modern metacells to graph-constrained representative
nodes.  Layout, palette, panels, line grammar, legends and exports remain those
of ``make_final_candidate_graph_publish_style_v15.py``.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def load_module(path: Path) -> Any:
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("cb_candidate_reference_v15", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def representative_indices(coords: np.ndarray, labels: np.ndarray, selected: set[int] | None = None) -> np.ndarray:
    allowed = np.ones(len(coords), dtype=bool)
    if selected is not None:
        allowed[:] = False
        valid = [int(index) for index in selected if 0 <= int(index) < len(coords)]
        allowed[valid] = True
    representatives: list[int] = []
    for label in np.unique(labels):
        indices = np.flatnonzero((labels == label) & allowed)
        if not len(indices):
            continue
        centroid = np.nanmedian(coords[indices], axis=0)
        distance = np.linalg.norm(coords[indices] - centroid, axis=1)
        representatives.append(int(indices[int(np.nanargmin(distance))]))
    return np.asarray(representatives, dtype=int)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-script", type=Path, required=True)
    parser.add_argument("--umap-root", type=Path, required=True)
    args, forwarded = parser.parse_known_args()
    module = load_module(args.reference_script.resolve())
    umap_root = args.umap_root.resolve()

    # The reference loader normally fits another 2-D UMAP that is immediately
    # replaced below.  Bypass that redundant fit without touching any graph or
    # figure routine.
    module.make_2d_projection = lambda reduced, method, random_state: (
        np.asarray(reduced)[:, :2],
        "temporary projection",
    )

    original_load_dataset = module.load_dataset

    def load_dataset_selected_umap(*pos: Any, **kw: Any):
        data, coords, _label = original_load_dataset(*pos, **kw)
        dataset = str(kw.get("dataset", pos[1] if len(pos) > 1 else data.name))
        path = umap_root / dataset / "00_umap_selection" / f"{dataset}_metacells_selected_umap.csv"
        frame = pd.read_csv(path).sort_values("metacell_index")
        selected = frame[["umap_1", "umap_2"]].to_numpy(float)
        if len(selected) != len(coords):
            raise ValueError(f"{dataset}: selected UMAP nodes={len(selected)} expected={len(coords)}")
        return data, selected, "selected graph-aware UMAP"

    module.load_dataset = load_dataset_selected_umap
    original_nodes = module.draw_metacell_nodes
    original_blobs = module.draw_cluster_blobs

    def display_nodes(ax: Any, coords: np.ndarray, data: Any, palette: dict[str, str], *pos: Any, **kw: Any) -> None:
        cluster_data = getattr(data, "cluster_data", None)
        if not cluster_data:
            return original_nodes(ax, coords, data, palette, *pos, **kw)
        labels = np.asarray(cluster_data["labels"], dtype=int)
        selected = kw.get("selected_meta")
        reps = representative_indices(np.asarray(coords), labels, selected)
        kw["selected_meta"] = set(map(int, reps))
        # Keep the accepted CB filled-node grammar for overview panels; root
        # panels retain their original requested fill state but now have <=k dots.
        return original_nodes(ax, coords, data, palette, *pos, **kw)

    def display_blobs(ax: Any, coords: np.ndarray, data: Any, palette: dict[str, str], *pos: Any, **kw: Any) -> None:
        cluster_data = getattr(data, "cluster_data", None)
        if not cluster_data:
            return original_blobs(ax, coords, data, palette, *pos, **kw)
        labels = np.asarray(cluster_data["labels"], dtype=int)
        reps = representative_indices(np.asarray(coords), labels)
        # Blob geometry is already supplied by the colored raw-cell manifold.
        # A sparse representative halo preserves the reference hierarchy.
        old_labels = data.node_labels
        old_obs = data.meta_obs
        try:
            data.node_labels = np.asarray(old_labels, dtype=object)[reps]
            data.meta_obs = old_obs.iloc[reps].copy()
            return original_blobs(ax, np.asarray(coords)[reps], data, palette, *pos, **kw)
        finally:
            data.node_labels = old_labels
            data.meta_obs = old_obs

    module.draw_metacell_nodes = display_nodes
    module.draw_cluster_blobs = display_blobs

    original_cluster_nodes = module._draw_metacell_clusters_v6

    def display_cluster_nodes(
        ax: Any,
        coords: np.ndarray,
        cluster_data: dict[str, Any],
        colors: list[str],
        *pos: Any,
        **kw: Any,
    ) -> None:
        labels = np.asarray(cluster_data["labels"], dtype=int)
        reps = representative_indices(np.asarray(coords), labels)
        reduced = dict(cluster_data)
        reduced["labels"] = labels[reps]
        weights = np.asarray(cluster_data.get("weights", np.ones(len(labels))), dtype=float)
        reduced["weights"] = weights[reps]
        return original_cluster_nodes(ax, np.asarray(coords)[reps], reduced, colors, *pos, **kw)

    module._draw_metacell_clusters_v6 = display_cluster_nodes

    def draw_pruned_decomposed(ax: Any, coords: np.ndarray, root_trees: dict[int, pd.DataFrame]) -> None:
        shared, unique_by_root = module._decompose_root_trees_v11(root_trees)
        shared = module._prune_edges_v15(shared, max_edges=14, score_quantile=0.45)
        module._draw_edge_frame_v11(
            ax, coords, shared, color="#6F7A84", lw_base=1.20, lw_gain=0.42, alpha=0.70, zorder=6
        )
        module._draw_tree_nodes_v11(
            ax, coords, [shared], facecolor="white", edgecolor="#8D98A3", size=14.0, alpha=0.76, zorder=6
        )
        for root_pos, frame in sorted(unique_by_root.items()):
            frame = module._prune_edges_v15(frame, max_edges=24, score_quantile=0.45)
            if frame.empty:
                continue
            color = module.root_color(int(root_pos))
            module._draw_edge_frame_v11(
                ax, coords, frame, color=color, lw_base=1.48, lw_gain=0.58, alpha=0.84, zorder=8
            )
            module._draw_tree_nodes_v11(
                ax, coords, [frame], facecolor=color, edgecolor="white", size=12.0, alpha=0.72, zorder=8
            )

    module._draw_decomposed_root_trees_v11 = draw_pruned_decomposed
    sys.argv = [str(args.reference_script), *forwarded]
    return int(module.main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
