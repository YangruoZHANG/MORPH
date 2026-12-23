#!/usr/bin/env python3
"""Build a display-only topology-aligned forest map for xenium_lung.

Frozen tau0 defines the progression axis and frozen branch IDs define the two
branch lanes. Expression PCs are used only for small local dispersion and for
placing non-T0 context metacells near their closest frozen T0 support. No method
output is modified and the resulting coordinates are not an expression UMAP.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from audit_and_select_realdata_display_embedding import load_dataset, setup_style
from build_unified_lung_root_balanced_embedding import (
    BASE,
    draw_cluster_panel,
    draw_t0_panel,
    formal_raw_clusters,
    root_owners,
)


ROOT_CENTRES = {
    "R0": np.array([-1.70, 0.88]),
    "R1": np.array([1.70, 0.88]),
    "R2": np.array([0.00, -1.18]),
}


def robust_z(values: np.ndarray) -> np.ndarray:
    centre = np.median(values)
    scale = np.quantile(np.abs(values - centre), 0.90)
    return np.clip((values - centre) / max(float(scale), 1e-8), -1, 1)


def supported_coordinates(data: dict) -> tuple[np.ndarray, np.ndarray]:
    n = data["adata"].n_obs
    coords = np.full((n, 2), np.nan, dtype=float)
    support = np.zeros(n, dtype=bool)
    for root_id, part in data["primary"].groupby("root_id", sort=True):
        root_id = str(root_id)
        positions = part["position"].to_numpy(int)
        tau = np.clip(part["pseudotime"].to_numpy(float), 0, 1)
        states = part["state_id"].astype(str).to_numpy()
        branches = part["branch_id"].astype(str).to_numpy()
        local_x = 1.48 * (tau - 0.5)
        local_y = np.zeros(len(part), dtype=float)
        for branch_index, branch_id in enumerate(sorted(set(branches))):
            branch_keep = (branches == branch_id) & ~np.isin(states, ["root", "trunk"])
            if not np.any(branch_keep):
                continue
            sign = -1.0 if branch_index == 0 else 1.0
            start = float(np.min(tau[branch_keep]))
            ramp = np.clip((tau[branch_keep] - start) / max(1.0 - start, 1e-8), 0, 1)
            local_y[branch_keep] = sign * (0.16 + 0.52 * ramp)
        local_y += 0.045 * robust_z(data["pcs"][positions, 1])
        local_y[np.isin(states, ["root", "trunk"])] *= 0.18
        coords[positions] = np.column_stack([local_x, local_y]) + ROOT_CENTRES[root_id]
        support[positions] = True
    return coords, support


def place_context(data: dict, coords: np.ndarray, support: np.ndarray, owners: np.ndarray) -> np.ndarray:
    out = coords.copy()
    for root_id in ["R0", "R1", "R2"]:
        train = np.flatnonzero(support & (owners == root_id))
        query = np.flatnonzero(~support & (owners == root_id))
        if not len(query):
            continue
        model = NearestNeighbors(n_neighbors=min(7, len(train))).fit(data["pcs"][train])
        distance, neighbor = model.kneighbors(data["pcs"][query])
        scale = np.median(distance[:, -1])
        weight = np.exp(-distance / max(float(scale), 1e-8))
        weight /= weight.sum(axis=1, keepdims=True)
        out[query] = np.einsum("ij,ijk->ik", weight, out[train][neighbor])
        out[query, 0] += 0.055 * robust_z(data["pcs"][query, 0])
        out[query, 1] += 0.075 * robust_z(data["pcs"][query, 2])
    return out


def raw_coordinates(project: Path, meta_coords: np.ndarray) -> pd.DataFrame:
    raw = pd.read_csv(project / BASE / "xenium_lung_raw_cells_selected_umap.csv.gz")
    meta = pd.read_csv(project / BASE / "xenium_lung_metacells_selected_umap.csv")
    base_meta = meta[["umap_1", "umap_2"]].to_numpy(float)
    index = raw["metacell_index"].to_numpy(int)
    residual = raw[["umap_1", "umap_2"]].to_numpy(float) - base_meta[index]
    radius = np.linalg.norm(residual, axis=1)
    scale = max(float(np.quantile(radius, 0.95)), 1e-8)
    residual = np.clip(residual / scale, -1.5, 1.5)
    raw["display_1"] = meta_coords[index, 0] + 0.052 * residual[:, 0]
    raw["display_2"] = meta_coords[index, 1] + 0.052 * residual[:, 1]
    return raw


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
    setup_style()
    data = load_dataset(project, "xenium_lung")
    owners, explicit = root_owners(data)
    coords, support = supported_coordinates(data)
    coords = place_context(data, coords, support, owners)
    raw = raw_coordinates(project, coords)
    raw_cluster = formal_raw_clusters(project, raw)

    pd.DataFrame({
        "unit_id": data["adata"].obs_names.astype(str),
        "display_1": coords[:, 0], "display_2": coords[:, 1],
        "display_root": owners, "is_frozen_T0_support": support,
        "explicit_soft_root": explicit,
    }).to_csv(output / "xenium_lung_topology_aligned_metacell_embedding.csv", index=False)
    raw.to_csv(output / "xenium_lung_topology_aligned_raw_cell_embedding.csv.gz", index=False)
    decision = {
        "dataset": "xenium_lung",
        "status": "DISPLAY_ONLY",
        "coordinate_type": "frozen_T0_topology_aligned_forest_map",
        "expression_embedding": False,
        "shared_by_clustering_and_trajectory_panels": True,
        "tau_axis": "frozen tau0",
        "branch_lanes": "frozen branch_id",
        "context_rule": "nearest frozen T0 support in standardized expression-PC space",
        "candidate_soft_root_T0_tau_or_topology_changed": False,
        "formal_realdata_relation_calls": 0,
        "formal_refinement_events": 0,
    }
    (output / "xenium_lung_topology_aligned_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.25), constrained_layout=True)
    draw_cluster_panel(axes[0], raw, raw_cluster)
    axes[0].set_title("a  Formal clusters in the T0-aligned map", loc="left", fontweight="bold")
    draw_t0_panel(axes[1], data, raw, coords)
    axes[1].set_title("b  Frozen T0 topology-aligned forest map", loc="left", fontweight="bold")
    for axis in axes:
        axis.set_aspect("equal", adjustable="datalim")
    for extension in ["png", "pdf", "svg"]:
        kwargs = {"dpi": 400} if extension == "png" else {}
        fig.savefig(output / f"xenium_lung_topology_aligned_preview.{extension}",
                    bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)
    print(output / "xenium_lung_topology_aligned_preview.png")


if __name__ == "__main__":
    main()
