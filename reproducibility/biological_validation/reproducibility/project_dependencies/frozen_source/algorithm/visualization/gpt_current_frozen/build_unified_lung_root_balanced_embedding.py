#!/usr/bin/env python3
"""Build one root-balanced display embedding shared by clustering and T0 panels.

The input is the frozen A0 trajectory-aware UMAP selected before the current
figure work. Each disconnected root component receives only a rigid rotation,
translation, and isotropic scale. Consequently, within-component neighbourhoods,
angles, and relative edge geometry are unchanged. The layout is display-only and
is never fed back into clustering, trajectory inference, or scoring.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestCentroid

from audit_and_select_realdata_display_embedding import (
    GRAY,
    ROOT_COLORS,
    draw_skeleton,
    load_dataset,
    root_cmap,
    setup_style,
)
BASE = Path("outputs/v7_8_1_frozen_A0_trajectory_aware_embedding/xenium_lung")
FORMAL_CLUSTERS = Path(
    "NicheForest_v7_4_6_all7_reproduction_bundle/data/xenium_lung/"
    "cell_cluster_mapping.csv"
)
CENTRES = {
    "R0": np.array([-1.32, 0.72]),
    "R1": np.array([1.32, 0.72]),
    "R2": np.array([0.00, -1.08]),
}
TARGET_RADIUS = {"R0": 0.82, "R1": 0.82, "R2": 0.82}
CLUSTER_COLORS = [
    "#4477AA", "#EE6677", "#228833", "#CC3311", "#AA3377", "#66CCEE",
    "#EE7733", "#0077BB", "#BBBB22", "#33BBEE", "#EE3377", "#009988",
    "#997700", "#CC6677", "#882255", "#44AA99", "#DDCC77",
]


def get_cluster_colors(n_clusters: int) -> list[str]:
    colors = list(CLUSTER_COLORS)
    seen = {color.lower() for color in colors}
    for cmap_name in ["tab20", "tab20b", "tab20c", "Set3", "Dark2", "Paired"]:
        cmap = plt.get_cmap(cmap_name)
        for index in range(getattr(cmap, "N", 20)):
            rgba = cmap(index)
            color = "#{:02x}{:02x}{:02x}".format(
                *[int(round(channel * 255)) for channel in rgba[:3]]
            )
            if color.lower() not in seen:
                colors.append(color)
                seen.add(color.lower())
            if len(colors) >= n_clusters:
                return colors[:n_clusters]
    return colors[:n_clusters]


def cluster_number(value: object) -> int:
    digits = "".join(character for character in str(value) if character.isdigit())
    return int(digits) if digits else 10**9


def read_base(project: Path, data: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    meta = pd.read_csv(project / BASE / "xenium_lung_metacells_selected_umap.csv")
    meta = meta.set_index(meta["node_name"].astype(str)).reindex(data["adata"].obs_names.astype(str))
    if meta[["umap_1", "umap_2"]].isna().any().any():
        raise ValueError("Frozen A0 metacell coordinates do not align with the current metacells")
    raw = pd.read_csv(project / BASE / "xenium_lung_raw_cells_selected_umap.csv.gz")
    return meta, raw


def root_owners(data: dict) -> tuple[np.ndarray, np.ndarray]:
    soft = pd.read_csv(data["paths"]["soft"]).set_index("unit_id")
    roots = [root_id for root_id in ["R0", "R1", "R2"] if root_id in soft.columns]
    soft = soft.reindex(data["adata"].obs_names.astype(str)).fillna(0.0)[roots]
    values = soft.to_numpy(float)
    owners = np.asarray(roots, dtype=object)[np.argmax(values, axis=1)]
    explicit = np.max(values, axis=1) > 0

    supported = data["primary"].copy()
    train_idx = supported["position"].to_numpy(int)
    train_labels = supported["root_id"].astype(str).to_numpy()
    centroid = NearestCentroid().fit(data["pcs"][train_idx], train_labels)
    owners[~explicit] = centroid.predict(data["pcs"][~explicit])
    return owners.astype(str), explicit


def component_transforms(base: np.ndarray, owners: np.ndarray) -> dict[str, dict[str, np.ndarray | float]]:
    transforms: dict[str, dict[str, np.ndarray | float]] = {}
    for root_id in ["R0", "R1", "R2"]:
        points = base[owners == root_id]
        centre = np.median(points, axis=0)
        centred = points - centre
        _, _, vh = np.linalg.svd(centred, full_matrices=False)
        rotation = vh.T
        rotated = centred @ rotation
        if np.corrcoef(rotated[:, 0], base[owners == root_id, 0])[0, 1] < 0:
            rotation[:, 0] *= -1
            rotated[:, 0] *= -1
        radius = float(np.quantile(np.linalg.norm(rotated, axis=1), 0.95))
        transforms[root_id] = {
            "source_centre": centre,
            "rotation": rotation,
            "source_radius_q95": max(radius, 1e-8),
            "target_centre": CENTRES[root_id],
            "target_radius": TARGET_RADIUS[root_id],
        }
    return transforms


def apply_transform(points: np.ndarray, root_id: str, transform: dict) -> np.ndarray:
    local = (points - transform["source_centre"]) @ transform["rotation"]
    local *= float(transform["target_radius"]) / float(transform["source_radius_q95"])
    return local + transform["target_centre"]


def transform_metacells(base: np.ndarray, owners: np.ndarray, transforms: dict) -> np.ndarray:
    out = np.zeros_like(base, dtype=float)
    for root_id in ["R0", "R1", "R2"]:
        keep = owners == root_id
        out[keep] = apply_transform(base[keep], root_id, transforms[root_id])
    return out


def transform_raw(raw: pd.DataFrame, owners: np.ndarray, transforms: dict) -> pd.DataFrame:
    raw = raw.copy()
    index = raw["metacell_index"].to_numpy(int)
    raw_owner = owners[index]
    base = raw[["umap_1", "umap_2"]].to_numpy(float)
    out = np.zeros_like(base)
    for root_id in ["R0", "R1", "R2"]:
        keep = raw_owner == root_id
        out[keep] = apply_transform(base[keep], root_id, transforms[root_id])
    raw["display_1"] = out[:, 0]
    raw["display_2"] = out[:, 1]
    raw["display_root"] = raw_owner
    return raw


def formal_raw_clusters(project: Path, raw: pd.DataFrame) -> np.ndarray:
    mapping = pd.read_csv(project / FORMAL_CLUSTERS)
    mapping = mapping.set_index(mapping["cell"].astype(str))
    values = mapping.reindex(raw["cell_id"].astype(str))["cluster"]
    if values.isna().any():
        raise ValueError("Frozen formal cell clusters do not align with the raw display rows")
    return values.astype(str).to_numpy()


def draw_cluster_panel(ax: plt.Axes, raw: pd.DataFrame, raw_cluster: np.ndarray) -> None:
    ordered = sorted(np.unique(raw_cluster), key=cluster_number)
    palette = dict(zip(ordered, get_cluster_colors(len(ordered))))
    rng = np.random.default_rng(20260815)
    take = np.arange(len(raw))
    if len(take) > 110000:
        take = np.sort(rng.choice(take, 110000, replace=False))
    ax.scatter(raw.iloc[take]["display_1"], raw.iloc[take]["display_2"], s=0.18,
               c=[palette[value] for value in raw_cluster[take]], alpha=0.38,
               linewidths=0, rasterized=True)
    ax.set_title("a  Unified clustering display", loc="left", fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_t0_panel(ax: plt.Axes, data: dict, raw: pd.DataFrame, coords: np.ndarray) -> None:
    ax.scatter(raw["display_1"], raw["display_2"], s=0.13, c=GRAY, alpha=0.075,
               linewidths=0, rasterized=True, zorder=0)
    raw_meta = raw["metacell_index"].to_numpy(int)
    for layer, (root_id, part) in enumerate(data["primary"].groupby("root_id", sort=True), start=1):
        tau = np.full(data["adata"].n_obs, np.nan)
        tau[part["position"].to_numpy(int)] = part["pseudotime"].to_numpy(float)
        raw_tau = tau[raw_meta]
        keep = np.isfinite(raw_tau)
        colors = root_cmap(ROOT_COLORS[root_id])(np.clip(raw_tau[keep], 0, 1))
        colors[:, 3] = 0.48
        ax.scatter(raw.loc[keep, "display_1"], raw.loc[keep, "display_2"], s=0.20,
                   c=colors, linewidths=0, rasterized=True, zorder=layer)
    draw_skeleton(ax, data, coords)
    ax.set_title("b  Unified frozen-T0 display", loc="left", fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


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
    meta, raw = read_base(project, data)
    owners, explicit = root_owners(data)
    base = meta[["umap_1", "umap_2"]].to_numpy(float)
    transforms = component_transforms(base, owners)
    coords = transform_metacells(base, owners, transforms)
    raw_out = transform_raw(raw, owners, transforms)
    raw_cluster = formal_raw_clusters(project, raw_out)

    meta_out = pd.DataFrame({
        "unit_id": data["adata"].obs_names.astype(str),
        "display_1": coords[:, 0], "display_2": coords[:, 1],
        "display_root": owners, "explicit_soft_root": explicit,
    })
    meta_out.to_csv(output / "xenium_lung_unified_root_balanced_metacell_embedding.csv", index=False)
    raw_out.to_csv(output / "xenium_lung_unified_root_balanced_raw_cell_embedding.csv.gz", index=False)

    serializable = {}
    for root_id, transform in transforms.items():
        serializable[root_id] = {
            key: value.tolist() if isinstance(value, np.ndarray) else float(value)
            for key, value in transform.items()
        }
    decision = {
        "dataset": "xenium_lung",
        "status": "DISPLAY_ONLY",
        "shared_by_clustering_and_trajectory_panels": True,
        "input_embedding": str(project / BASE / "xenium_lung_metacells_selected_umap.csv"),
        "input_embedding_trustworthiness": 0.7994959914421405,
        "operation": "per-disconnected-root rigid rotation, translation, and isotropic scaling",
        "within_root_geometry_changed": False,
        "candidate_soft_root_T0_tau_or_topology_changed": False,
        "explicit_soft_owner_fraction": float(np.mean(explicit)),
        "unassigned_owner_rule": "nearest frozen-T0 root centroid in standardized expression-PC space",
        "transforms": serializable,
    }
    (output / "xenium_lung_unified_root_balanced_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)
    draw_cluster_panel(axes[0], raw_out, raw_cluster)
    draw_t0_panel(axes[1], data, raw_out, coords)
    for axis in axes:
        axis.set_aspect("equal", adjustable="datalim")
    fig.savefig(output / "xenium_lung_unified_embedding_preview.png", dpi=400,
                bbox_inches="tight", facecolor="white")
    fig.savefig(output / "xenium_lung_unified_embedding_preview.pdf",
                bbox_inches="tight", facecolor="white")
    fig.savefig(output / "xenium_lung_unified_embedding_preview.svg",
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(output / "xenium_lung_unified_embedding_preview.png")


if __name__ == "__main__":
    main()
