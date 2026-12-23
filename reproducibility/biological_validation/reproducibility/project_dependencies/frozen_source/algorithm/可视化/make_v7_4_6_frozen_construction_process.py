#!/usr/bin/env python
"""Rebuild the legacy CB construction figures from formal NicheForest results.

The legacy visual grammar is preserved (white canvas, spatial background,
six-panel overview, per-root 2x3 audit, editable vector exports), while every
panel is sourced only from exact-anchor / fixed-boundary Markov / BASE_ONLY /
component-wise MST outputs.

No tree, root, membership, component, edge rule, or direction is recomputed or
changed.  The script validates the reconstructable BASE_ONLY component topology
against COMPONENT_DETAIL.csv before plotting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


DATASETS = [
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
    "GSE",
]

DISPLAY_NAMES = {
    "GSE193460": "GSE193460",
    "GSE245582": "GSE245582",
    "xenium_breast": "Xenium breast",
    "xenium_lung": "Xenium lung",
    "xenium_melanoma": "Xenium melanoma",
    "xenium_pancreatic": "Xenium pancreatic",
    "GSE": "Pooled GSE",
}

# The fourth root is deliberately yellow, matching the approved GSE revision.
ROOT_COLORS = [
    "#C62828",
    "#1E5BD7",
    "#15803D",
    "#D5A000",
    "#7C3AED",
    "#0891B2",
    "#EA580C",
    "#DB2777",
]

COMPARTMENT_COLORS = {
    "tumor_epithelial": "#C62828",
    "lymphoid": "#1E5BD7",
    "myeloid": "#D97706",
    "endothelial_vascular": "#0F9D8A",
    "stromal_fibroblast": "#7C3AED",
    "perivascular_smooth_muscle": "#A16207",
    "unknown": "#9CA3AF",
}

COMPONENT_COLORS = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#6A3D9A",
    "#8C564B",
]

BACKGROUND = "#E5E7EB"
BACKGROUND_DARK = "#B8BEC5"
INK = "#202124"
MUTED = "#646A70"
ELIGIBLE = "#16A34A"
INELIGIBLE = "#DC2626"
UNSUPPORTED = "#9CA3AF"
EPS = 1e-12

STAGE_SPECS = [
    ("01_spatial_slice", "01  Spatial slice and metacell centroids"),
    ("02B_biological_domains", "02B  Biological domains"),
    ("03_exact_anchor_markov_membership", "03  Exact-anchor Markov membership"),
    ("04_base_only_root_supported_graph", "04  BASE_ONLY root-supported graph"),
    ("05_evidence_semantics_audit", "05  Evidence-semantics audit"),
    ("06_all_components_retained", "06  All connected components retained"),
    ("07_final_component_mst_forest", "07  Final relation-aware component-wise MST forest"),
]

OVERVIEW_TITLES = [
    "A  Biological domains",
    "B  Exact-anchor Markov membership",
    "C  BASE_ONLY root-supported graph",
    "D  Evidence-semantics audit",
    "E  All components retained",
    "F  Final component-wise MST forest",
]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def to_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def clean_label(value: object) -> str:
    return str(value).replace("_", " ").strip().title()


def root_color(root_index: int) -> str:
    return ROOT_COLORS[root_index % len(ROOT_COLORS)]


def deterministic_indices(n: int, maximum: int) -> np.ndarray:
    if n <= maximum:
        return np.arange(n, dtype=int)
    return np.linspace(0, n - 1, maximum, dtype=int)


def figure_hash(paths: Sequence[Path]) -> str:
    h = hashlib.sha256()
    for path in paths:
        h.update(path.name.encode("utf-8"))
        h.update(str(path.stat().st_size).encode("ascii"))
        h.update(str(path.stat().st_mtime_ns).encode("ascii"))
    return h.hexdigest()


@dataclass
class DatasetData:
    name: str
    display_name: str
    cells: pd.DataFrame
    sampled_cells: pd.DataFrame
    nodes: pd.DataFrame
    edges: pd.DataFrame
    roots: list[str]
    anchors: pd.DataFrame
    u: pd.DataFrame
    a_sharp: pd.DataFrame
    detail: pd.DataFrame
    mst: pd.DataFrame
    supported_edges: dict[str, pd.DataFrame]
    component_lookup: dict[str, dict[int, int]]
    xlim: tuple[float, float]
    ylim: tuple[float, float]
    audit: dict[str, object]

    @property
    def coords(self) -> np.ndarray:
        return self.nodes[["x", "y"]].to_numpy(float)

    def root_index(self, root: str) -> int:
        return self.roots.index(root)

    def u_col(self, root: str) -> str:
        return f"U_{root}"

    def a_col(self, root: str) -> str:
        return f"A_sharp_{root}"


def load_dataset(
    bundle: Path,
    name: str,
    max_cells: int,
    results_root: Path | None = None,
) -> DatasetData:
    data_dir = bundle / "data" / name
    result_dir = (
        results_root / name
        if results_root is not None
        else bundle / "reproduced_results_test" / name
    )
    h5ad_path = bundle / "data" / "raw_h5ad" / f"{name}.h5ad"

    mapping = read_csv(data_dir / "cell_to_metacell.csv")
    nodes = read_csv(data_dir / "biological_node_domains.csv")
    edges = read_csv(data_dir / "candidate_graph_edges.csv")
    selected = read_csv(data_dir / "selected_root_clusters.csv")
    anchors = read_csv(result_dir / "ROOT_ANCHOR_SETS.csv")
    u = read_csv(result_dir / "U_BY_NODE.csv")
    a_sharp = read_csv(result_dir / "A_SHARP_BY_NODE.csv")
    detail = read_csv(result_dir / "COMPONENT_DETAIL.csv")
    mst = read_csv(result_dir / "COMPONENT_MST_EDGES.csv")

    roots = selected["root_id"].astype(str).tolist()
    if roots != [c.removeprefix("U_") for c in u.columns if c.startswith("U_")]:
        raise ValueError(f"{name}: selected-root order does not match U columns")

    adata = ad.read_h5ad(h5ad_path, backed="r")
    if "spatial" not in adata.obsm:
        adata.file.close()
        raise ValueError(f"{name}: raw h5ad has no obsm['spatial']")
    spatial = np.asarray(adata.obsm["spatial"], dtype=float)[:, :2]
    obs_names = np.asarray(adata.obs_names.astype(str))
    n_cells = adata.n_obs
    adata.file.close()

    if len(mapping) != n_cells:
        raise ValueError(f"{name}: cell mapping length {len(mapping)} != h5ad n_obs {n_cells}")
    mapping = mapping.sort_values("cell_index").reset_index(drop=True)
    idx = mapping["cell_index"].to_numpy(int)
    if not np.array_equal(idx, np.arange(n_cells)):
        raise ValueError(f"{name}: cell_index is not an exact 0..n-1 bijection")
    mapped_names = (
        mapping["cell_name"].astype(str).str.replace(r"\.0$", "", regex=True).to_numpy()
    )
    normalized_obs = pd.Series(obs_names).str.replace(r"\.0$", "", regex=True).to_numpy()
    if not np.array_equal(mapped_names, normalized_obs):
        raise ValueError(f"{name}: cell_name does not exactly align with h5ad obs_names")

    cells = mapping.copy()
    cells["x"] = spatial[:, 0]
    cells["y"] = spatial[:, 1]
    cells["metacell_id"] = cells["metacell_id"].astype(str)

    centroid = (
        cells.groupby("metacell_id", sort=False)[["x", "y"]]
        .mean()
        .reset_index()
        .rename(columns={"metacell_id": "node_name"})
    )
    nodes["node_name"] = nodes["node_name"].astype(str)
    nodes = nodes.merge(centroid, on="node_name", how="left", validate="one_to_one")
    if nodes[["x", "y"]].isna().any().any():
        missing = nodes.loc[nodes["x"].isna(), "node_name"].tolist()[:10]
        raise ValueError(f"{name}: metacells without spatial centroid: {missing}")
    nodes = nodes.sort_values("node_id").reset_index(drop=True)
    if not np.array_equal(nodes["node_id"].to_numpy(int), np.arange(len(nodes))):
        raise ValueError(f"{name}: node_id is not a dense 0..n-1 index")

    u = u.sort_values("node_id").reset_index(drop=True)
    a_sharp = a_sharp.sort_values("node_id").reset_index(drop=True)
    if not np.array_equal(nodes["node_name"].to_numpy(), u["node_name"].astype(str).to_numpy()):
        raise ValueError(f"{name}: U node order mismatch")
    if not np.array_equal(nodes["node_name"].to_numpy(), a_sharp["node_name"].astype(str).to_numpy()):
        raise ValueError(f"{name}: A_SHARP node order mismatch")

    root_u = u[[f"U_{r}" for r in roots]].to_numpy(float)
    root_a = a_sharp[[f"A_sharp_{r}" for r in roots]].to_numpy(float)
    winner = np.argmax(root_a, axis=1)
    winner_value = root_a[np.arange(len(nodes)), winner]
    positive_roots = (root_u > EPS).sum(axis=1)
    nodes["root_winner_index"] = winner
    nodes["root_winner_value"] = winner_value
    nodes["n_positive_roots"] = positive_roots

    node_to_winner = dict(zip(nodes["node_name"], winner))
    node_to_value = dict(zip(nodes["node_name"], winner_value))
    node_to_positive = dict(zip(nodes["node_name"], positive_roots))
    cells["root_winner_index"] = cells["metacell_id"].map(node_to_winner).astype(int)
    cells["root_winner_value"] = cells["metacell_id"].map(node_to_value).astype(float)
    cells["n_positive_roots"] = cells["metacell_id"].map(node_to_positive).astype(int)

    sampled = cells.iloc[deterministic_indices(len(cells), max_cells)].copy()

    edges = edges.copy()
    edges["source"] = pd.to_numeric(edges["source"], errors="raise").astype(int)
    edges["target"] = pd.to_numeric(edges["target"], errors="raise").astype(int)
    edges["trajectory_edge_eligible"] = to_bool(edges["trajectory_edge_eligible"])

    supported_edges: dict[str, pd.DataFrame] = {}
    component_lookup: dict[str, dict[int, int]] = {}
    topology_rows = []
    for root in roots:
        uv = u[f"U_{root}"].to_numpy(float)
        mask = (
            edges["trajectory_edge_eligible"].to_numpy(bool)
            & (uv[edges["source"].to_numpy()] > EPS)
            & (uv[edges["target"].to_numpy()] > EPS)
        )
        supported = edges.loc[mask].copy()
        supported_edges[root] = supported

        graph = nx.Graph()
        positive_nodes = np.flatnonzero(uv > EPS).tolist()
        graph.add_nodes_from(positive_nodes)
        graph.add_edges_from(supported[["source", "target"]].itertuples(index=False, name=None))
        reconstructed = [set(c) for c in nx.connected_components(graph)]
        reconstructed.sort(key=lambda x: (-len(x), min(x)))

        formal = detail[detail["root_cluster"].astype(str) == root].copy()
        formal_sets = [
            set(map(int, str(value).split("|"))) if str(value) else set()
            for value in formal["node_ids"]
        ]
        if {frozenset(x) for x in reconstructed} != {frozenset(x) for x in formal_sets}:
            raise ValueError(f"{name}/{root}: reconstructed BASE_ONLY components differ from formal output")

        lookup: dict[int, int] = {}
        for row in formal.itertuples(index=False):
            for node in map(int, str(row.node_ids).split("|")):
                lookup[node] = int(row.component_id)
        component_lookup[root] = lookup

        formal_mst = mst[mst["root_cluster"].astype(str) == root]
        expected_mst = int(formal["n_mst_edges"].sum())
        if len(formal_mst) != expected_mst:
            raise ValueError(
                f"{name}/{root}: MST rows {len(formal_mst)} != COMPONENT_DETAIL total {expected_mst}"
            )
        topology_rows.append(
            {
                "root": root,
                "positive_nodes": len(positive_nodes),
                "base_pass_edges": len(supported),
                "components": len(formal),
                "mst_edges": len(formal_mst),
                "topology_match": True,
            }
        )

    anchors["root_cluster"] = anchors["root_cluster"].astype(str)
    anchors["anchor_metacell"] = anchors["anchor_metacell"].astype(str)
    anchors = anchors.merge(
        nodes[["node_id", "node_name", "x", "y"]],
        left_on="anchor_metacell",
        right_on="node_name",
        how="left",
        validate="many_to_one",
    )
    if anchors[["x", "y"]].isna().any().any():
        raise ValueError(f"{name}: an exact anchor has no metacell coordinate")

    x = cells["x"].to_numpy(float)
    y = cells["y"].to_numpy(float)
    xpad = max((np.nanmax(x) - np.nanmin(x)) * 0.025, 1.0)
    ypad = max((np.nanmax(y) - np.nanmin(y)) * 0.025, 1.0)

    audit = {
        "dataset": name,
        "n_cells": n_cells,
        "n_nodes": len(nodes),
        "n_candidate_edges": len(edges),
        "n_roots": len(roots),
        "n_components": len(detail),
        "n_mst_edges": len(mst),
        "cell_id_alignment": "exact",
        "topology_validation": topology_rows,
    }
    return DatasetData(
        name=name,
        display_name=DISPLAY_NAMES.get(name, name),
        cells=cells,
        sampled_cells=sampled,
        nodes=nodes,
        edges=edges,
        roots=roots,
        anchors=anchors,
        u=u,
        a_sharp=a_sharp,
        detail=detail,
        mst=mst,
        supported_edges=supported_edges,
        component_lookup=component_lookup,
        xlim=(float(np.nanmin(x) - xpad), float(np.nanmax(x) + xpad)),
        ylim=(float(np.nanmin(y) - ypad), float(np.nanmax(y) + ypad)),
        audit=audit,
    )


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def prepare_axis(ax: plt.Axes, data: DatasetData, title: str | None = None) -> None:
    ax.set_xlim(*data.xlim)
    ax.set_ylim(*data.ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, loc="left", pad=8)


def draw_background(
    ax: plt.Axes,
    data: DatasetData,
    color: str = BACKGROUND,
    alpha: float = 0.75,
    size: float = 1.2,
) -> None:
    c = data.sampled_cells
    ax.scatter(c["x"], c["y"], s=size, c=color, alpha=alpha, linewidths=0, rasterized=True)


def segments_from_edges(data: DatasetData, edges: pd.DataFrame) -> np.ndarray:
    if edges.empty:
        return np.empty((0, 2, 2), dtype=float)
    xy = data.coords
    src = edges["source"].to_numpy(int)
    dst = edges["target"].to_numpy(int)
    return np.stack([xy[src], xy[dst]], axis=1)


def draw_edges(
    ax: plt.Axes,
    data: DatasetData,
    edges: pd.DataFrame,
    color: str | Sequence[str],
    linewidth: float = 0.7,
    alpha: float = 0.65,
    zorder: float = 3,
) -> None:
    segments = segments_from_edges(data, edges)
    if len(segments) == 0:
        return
    collection = LineCollection(
        segments,
        colors=color,
        linewidths=linewidth,
        alpha=alpha,
        zorder=zorder,
        rasterized=len(segments) > 15000,
    )
    ax.add_collection(collection)


def draw_nodes(
    ax: plt.Axes,
    data: DatasetData,
    node_ids: Iterable[int] | None = None,
    color: str | Sequence[str] = INK,
    size: float = 7,
    alpha: float = 0.9,
    edgecolors: str = "none",
    linewidths: float = 0,
    zorder: float = 4,
) -> None:
    nodes = data.nodes if node_ids is None else data.nodes.iloc[list(node_ids)]
    ax.scatter(
        nodes["x"],
        nodes["y"],
        s=size,
        c=color,
        alpha=alpha,
        edgecolors=edgecolors,
        linewidths=linewidths,
        zorder=zorder,
    )


def draw_exact_anchors(
    ax: plt.Axes,
    data: DatasetData,
    roots: Sequence[str] | None = None,
    labels: bool = False,
) -> None:
    selected_roots = list(roots) if roots is not None else data.roots
    for root in selected_roots:
        group = data.anchors[data.anchors["root_cluster"] == root].copy()
        if group.empty:
            continue
        color = root_color(data.root_index(root))
        weights = group["cluster_mass_weight"].to_numpy(float)
        sizes = 10 + 55 * np.sqrt(weights / max(weights.max(), EPS))
        ax.scatter(
            group["x"],
            group["y"],
            s=sizes,
            c=color,
            edgecolors="white",
            linewidths=0.35,
            alpha=0.95,
            zorder=8,
        )
        representative = group.sort_values(
            ["cluster_mass_weight", "anchor_metacell"], ascending=[False, True]
        ).iloc[0]
        ax.scatter(
            [representative["x"]],
            [representative["y"]],
            s=150,
            marker="*",
            c=color,
            edgecolors=INK,
            linewidths=0.8,
            zorder=10,
        )
        if labels:
            ax.annotate(
                root,
                (representative["x"], representative["y"]),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=8,
                weight="bold",
                color=color,
                zorder=11,
            )


def root_legend(data: DatasetData) -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            color=root_color(i),
            marker="*",
            markeredgecolor=INK,
            linewidth=1.8,
            markersize=9,
            label=root,
        )
        for i, root in enumerate(data.roots)
    ]


def panel_spatial(ax: plt.Axes, data: DatasetData, legend: bool = True) -> None:
    draw_background(ax, data, BACKGROUND_DARK, 0.58, 1.2)
    draw_nodes(ax, data, color="white", size=12, alpha=0.9, edgecolors=INK, linewidths=0.25)
    draw_exact_anchors(ax, data, labels=True)
    if legend:
        ax.legend(
            handles=[
                Line2D([0], [0], marker=".", color=BACKGROUND_DARK, lw=0, label="Raw cells"),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    markerfacecolor="white",
                    markeredgecolor=INK,
                    lw=0,
                    label="Metacell centroid",
                ),
                Line2D([0], [0], marker="*", color=INK, lw=0, label="Highest-mass exact anchor"),
            ],
            loc="lower left",
            frameon=False,
            fontsize=7,
        )


def panel_domains(ax: plt.Axes, data: DatasetData, legend: bool = True) -> None:
    cells = data.sampled_cells
    labels = cells["cell_inferred_compartment"].fillna("unknown").astype(str)
    colors = [COMPARTMENT_COLORS.get(v, COMPARTMENT_COLORS["unknown"]) for v in labels]
    ax.scatter(
        cells["x"],
        cells["y"],
        s=1.5,
        c=colors,
        alpha=0.55,
        linewidths=0,
        rasterized=True,
    )
    node_colors = [
        COMPARTMENT_COLORS.get(str(v), COMPARTMENT_COLORS["unknown"])
        for v in data.nodes["major_compartment"].fillna("unknown")
    ]
    draw_nodes(
        ax,
        data,
        color=node_colors,
        size=12,
        alpha=0.9,
        edgecolors="white",
        linewidths=0.25,
    )
    draw_exact_anchors(ax, data)
    if legend:
        present = set(data.nodes["major_compartment"].fillna("unknown").astype(str))
        handles = [
            Patch(facecolor=color, edgecolor="none", label=clean_label(label))
            for label, color in COMPARTMENT_COLORS.items()
            if label in present
        ]
        ax.legend(
            handles=handles,
            loc="lower left",
            frameon=False,
            fontsize=6.5,
            ncol=2 if len(handles) > 4 else 1,
        )


def root_rgba(data: DatasetData, indices: np.ndarray, values: np.ndarray) -> np.ndarray:
    rgba = np.zeros((len(indices), 4), float)
    for i in range(len(data.roots)):
        mask = indices == i
        rgba[mask, :3] = matplotlib.colors.to_rgb(root_color(i))
    rgba[:, 3] = np.clip(0.10 + 0.90 * np.sqrt(np.clip(values, 0, 1)), 0.10, 1.0)
    return rgba


def panel_membership(
    ax: plt.Axes,
    data: DatasetData,
    legend: bool = True,
    focal_root: str | None = None,
) -> None:
    draw_background(ax, data, BACKGROUND, 0.45, 1.0)
    if focal_root is None:
        cells = data.sampled_cells
        ax.scatter(
            cells["x"],
            cells["y"],
            s=1.8,
            c=root_rgba(
                data,
                cells["root_winner_index"].to_numpy(int),
                cells["root_winner_value"].to_numpy(float),
            ),
            linewidths=0,
            rasterized=True,
            zorder=2,
        )
        draw_nodes(
            ax,
            data,
            color=root_rgba(
                data,
                data.nodes["root_winner_index"].to_numpy(int),
                data.nodes["root_winner_value"].to_numpy(float),
            ),
            size=12,
            alpha=1.0,
            edgecolors="none",
            zorder=4,
        )
        shared = data.nodes.index[data.nodes["n_positive_roots"] > 1].to_numpy()
        if len(shared):
            draw_nodes(
                ax,
                data,
                shared,
                color="none",
                size=19,
                alpha=1,
                edgecolors=INK,
                linewidths=0.45,
                zorder=5,
            )
        draw_exact_anchors(ax, data, labels=True)
        if legend:
            handles = root_legend(data) + [
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    markerfacecolor="none",
                    markeredgecolor=INK,
                    lw=0,
                    label="Positive U for >1 root",
                )
            ]
            ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=7, ncol=2)
    else:
        color = root_color(data.root_index(focal_root))
        values_by_node = dict(
            zip(data.nodes["node_name"], data.a_sharp[data.a_col(focal_root)].to_numpy(float))
        )
        cells = data.sampled_cells
        values = cells["metacell_id"].map(values_by_node).fillna(0).to_numpy(float)
        rgba = np.tile(np.asarray(matplotlib.colors.to_rgba(color)), (len(cells), 1))
        rgba[:, 3] = np.where(values > 0, 0.08 + 0.92 * np.sqrt(values), 0.025)
        ax.scatter(
            cells["x"],
            cells["y"],
            s=1.8,
            c=rgba,
            linewidths=0,
            rasterized=True,
            zorder=2,
        )
        node_values = data.a_sharp[data.a_col(focal_root)].to_numpy(float)
        supported = np.flatnonzero(node_values > 0)
        node_rgba = np.tile(np.asarray(matplotlib.colors.to_rgba(color)), (len(supported), 1))
        node_rgba[:, 3] = 0.10 + 0.90 * np.sqrt(node_values[supported])
        draw_nodes(ax, data, supported, color=node_rgba, size=14, alpha=1, zorder=4)
        draw_exact_anchors(ax, data, roots=[focal_root], labels=True)
        if legend:
            ax.legend(
                handles=[
                    Line2D([0], [0], color=color, lw=5, alpha=0.95, label="High A_sharp"),
                    Line2D([0], [0], color=color, lw=5, alpha=0.20, label="Low A_sharp"),
                    Line2D(
                        [0],
                        [0],
                        marker="*",
                        markerfacecolor=color,
                        markeredgecolor=INK,
                        lw=0,
                        label="Highest-mass exact anchor",
                    ),
                ],
                loc="lower left",
                frameon=False,
                fontsize=7,
            )


def panel_base_graph(
    ax: plt.Axes,
    data: DatasetData,
    legend: bool = True,
    focal_root: str | None = None,
) -> None:
    draw_background(ax, data, BACKGROUND, 0.45, 1.0)
    roots = [focal_root] if focal_root else data.roots
    for root in roots:
        color = root_color(data.root_index(root))
        draw_edges(ax, data, data.supported_edges[root], color, 0.65, 0.38, 3)
        uv = data.u[data.u_col(root)].to_numpy(float)
        positive = np.flatnonzero(uv > EPS)
        draw_nodes(ax, data, positive, color=color, size=5.5, alpha=0.55, zorder=4)
    draw_exact_anchors(ax, data, roots=roots, labels=focal_root is not None)
    if legend:
        handles = (
            root_legend(data)
            if focal_root is None
            else [
                Line2D(
                    [0],
                    [0],
                    color=root_color(data.root_index(focal_root)),
                    lw=2,
                    label=f"{focal_root}: BASE_PASS",
                )
            ]
        )
        handles += [
            Line2D([0], [0], color="none", label="BASE_PASS = eligible"),
            Line2D([0], [0], color="none", label="+ U(source)>0 + U(target)>0"),
        ]
        ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=7, ncol=2)


def edge_audit_masks(data: DatasetData, focal_root: str | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eligible = data.edges["trajectory_edge_eligible"].to_numpy(bool)
    if focal_root is None:
        union_supported = np.zeros(len(data.edges), dtype=bool)
        keys = {}
        for i, row in enumerate(data.edges[["source", "target"]].itertuples(index=False)):
            keys[(min(int(row.source), int(row.target)), max(int(row.source), int(row.target)))] = i
        for root in data.roots:
            for row in data.supported_edges[root][["source", "target"]].itertuples(index=False):
                key = (min(int(row.source), int(row.target)), max(int(row.source), int(row.target)))
                if key in keys:
                    union_supported[keys[key]] = True
        supported = union_supported
    else:
        uv = data.u[data.u_col(focal_root)].to_numpy(float)
        supported = (
            eligible
            & (uv[data.edges["source"].to_numpy(int)] > EPS)
            & (uv[data.edges["target"].to_numpy(int)] > EPS)
        )
    return ~eligible, eligible & ~supported, supported


def panel_evidence_audit(
    ax: plt.Axes,
    data: DatasetData,
    legend: bool = True,
    focal_root: str | None = None,
) -> None:
    draw_background(ax, data, BACKGROUND, 0.35, 1.0)
    ineligible, eligible_unsupported, supported = edge_audit_masks(data, focal_root)
    draw_edges(ax, data, data.edges.loc[eligible_unsupported], UNSUPPORTED, 0.45, 0.18, 2)
    draw_edges(ax, data, data.edges.loc[ineligible], INELIGIBLE, 0.55, 0.25, 3)
    draw_edges(ax, data, data.edges.loc[supported], ELIGIBLE, 0.8, 0.62, 4)
    draw_exact_anchors(
        ax,
        data,
        roots=[focal_root] if focal_root else data.roots,
        labels=focal_root is not None,
    )
    if legend:
        ax.legend(
            handles=[
                Line2D([0], [0], color=ELIGIBLE, lw=2, label=f"BASE_PASS ({supported.sum():,})"),
                Line2D(
                    [0],
                    [0],
                    color=UNSUPPORTED,
                    lw=2,
                    label=f"Eligible, no focal/any-root support ({eligible_unsupported.sum():,})",
                ),
                Line2D(
                    [0],
                    [0],
                    color=INELIGIBLE,
                    lw=2,
                    label=f"Input-ineligible ({ineligible.sum():,})",
                ),
                Line2D([0], [0], color="none", label="CMI/stability/similarity: diagnostic only"),
                Line2D([0], [0], color="none", label="not_inferred direction never fails an edge"),
            ],
            loc="lower left",
            frameon=False,
            fontsize=6.7,
        )


def component_edge_groups(data: DatasetData, root: str) -> list[tuple[int, pd.DataFrame, float]]:
    supported = data.supported_edges[root].copy()
    lookup = data.component_lookup[root]
    supported["component_id"] = supported["source"].map(lookup).astype(int)
    details = data.detail[data.detail["root_cluster"].astype(str) == root].copy()
    mass = dict(zip(details["component_id"].astype(int), details["U_mass"].astype(float)))
    groups = [
        (int(cid), group, float(mass.get(int(cid), 0.0)))
        for cid, group in supported.groupby("component_id", sort=False)
    ]
    groups.sort(key=lambda x: (-x[2], x[0]))
    return groups


def panel_components(
    ax: plt.Axes,
    data: DatasetData,
    legend: bool = True,
    focal_root: str | None = None,
) -> None:
    draw_background(ax, data, BACKGROUND, 0.38, 1.0)
    roots = [focal_root] if focal_root else data.roots
    if focal_root:
        groups = component_edge_groups(data, focal_root)
        for rank, (cid, group, _) in enumerate(groups):
            color = COMPONENT_COLORS[rank % len(COMPONENT_COLORS)] if rank < 8 else BACKGROUND_DARK
            alpha = 0.78 if rank < 8 else 0.28
            width = 1.05 if rank < 8 else 0.45
            draw_edges(ax, data, group, color, width, alpha, 3)
        uv = data.u[data.u_col(focal_root)].to_numpy(float)
        draw_nodes(
            ax,
            data,
            np.flatnonzero(uv > EPS),
            color=root_color(data.root_index(focal_root)),
            size=6,
            alpha=0.55,
            zorder=4,
        )
    else:
        for root in roots:
            color = root_color(data.root_index(root))
            groups = component_edge_groups(data, root)
            for rank, (_, group, _) in enumerate(groups):
                draw_edges(
                    ax,
                    data,
                    group,
                    color,
                    0.55 if rank < 8 else 0.35,
                    0.42 if rank < 8 else 0.14,
                    3,
                )
    draw_exact_anchors(ax, data, roots=roots, labels=focal_root is not None)
    if legend:
        if focal_root:
            n_components = int(
                (data.detail["root_cluster"].astype(str) == focal_root).sum()
            )
            handles = [
                Patch(facecolor=COMPONENT_COLORS[i], label=f"Component rank {i + 1}")
                for i in range(min(4, n_components))
            ]
            handles.append(Patch(facecolor=BACKGROUND_DARK, label="All remaining components"))
            handles.append(Line2D([0], [0], color="none", label=f"All {n_components} retained"))
        else:
            handles = root_legend(data)
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color="none",
                    label=f"All {len(data.detail):,} root-components retained",
                )
            )
        ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=7, ncol=2)


def panel_final(
    ax: plt.Axes,
    data: DatasetData,
    legend: bool = True,
    focal_root: str | None = None,
) -> None:
    draw_background(ax, data, BACKGROUND, 0.42, 1.0)
    if focal_root:
        other = data.mst[data.mst["root_cluster"].astype(str) != focal_root]
        draw_edges(ax, data, other, "#B9BDC3", 0.45, 0.16, 2)
        focal = data.mst[data.mst["root_cluster"].astype(str) == focal_root]
        color = root_color(data.root_index(focal_root))
        draw_edges(ax, data, focal, color, 1.05, 0.82, 4)
        uv = data.u[data.u_col(focal_root)].to_numpy(float)
        draw_nodes(ax, data, np.flatnonzero(uv > EPS), color=color, size=6, alpha=0.58, zorder=5)
        roots = [focal_root]
    else:
        for root in data.roots:
            group = data.mst[data.mst["root_cluster"].astype(str) == root]
            color = root_color(data.root_index(root))
            draw_edges(ax, data, group, color, 0.85, 0.63, 3)
        roots = data.roots
    draw_exact_anchors(ax, data, roots=roots, labels=focal_root is not None)
    if legend:
        handles = (
            root_legend(data)
            if focal_root is None
            else [
                Line2D(
                    [0],
                    [0],
                    color=root_color(data.root_index(focal_root)),
                    lw=2,
                    label=f"{focal_root} component MSTs",
                ),
                Line2D([0], [0], color="#B9BDC3", lw=2, label="Other roots"),
            ]
        )
        handles += [
            Line2D([0], [0], color="none", label="Undirected formal topology"),
            Line2D([0], [0], color="none", label="Independent MST inside every component"),
        ]
        ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=7, ncol=2)


def panel_root_audit(ax: plt.Axes, data: DatasetData, root: str, legend: bool = True) -> None:
    draw_background(ax, data, BACKGROUND, 0.32, 1.0)
    color = root_color(data.root_index(root))
    draw_edges(ax, data, data.supported_edges[root], color, 0.45, 0.18, 2)
    focal_mst = data.mst[data.mst["root_cluster"].astype(str) == root]
    draw_edges(ax, data, focal_mst, color, 1.1, 0.90, 4)
    draw_exact_anchors(ax, data, roots=[root], labels=True)
    formal = data.detail[data.detail["root_cluster"].astype(str) == root]
    uv = data.u[data.u_col(root)].to_numpy(float)
    eligible = data.edges["trajectory_edge_eligible"].to_numpy(bool)
    text = (
        f"Exact anchors: {int((data.anchors.root_cluster == root).sum()):,}\n"
        f"Positive-U nodes: {(uv > EPS).sum():,}\n"
        f"Candidate edges: {len(data.edges):,}\n"
        f"Input-eligible edges: {eligible.sum():,}\n"
        f"BASE_PASS edges: {len(data.supported_edges[root]):,}\n"
        f"Connected components: {len(formal):,}\n"
        f"Component MST edges: {len(focal_mst):,}\n\n"
        "No CMI/stability/similarity hard deletion\n"
        "No bridge, merge, pruning, or component filtering"
    )
    ax.text(
        0.985,
        0.985,
        text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
        color=INK,
        bbox={"facecolor": "white", "edgecolor": "#D1D5DB", "alpha": 0.92, "pad": 5},
        zorder=20,
    )
    if legend:
        ax.legend(
            handles=[
                Line2D([0], [0], color=color, lw=1, alpha=0.25, label="BASE_PASS graph"),
                Line2D([0], [0], color=color, lw=2.2, label="Component-wise MST"),
            ],
            loc="lower left",
            frameon=False,
            fontsize=7,
        )


def panel_function(index: int) -> Callable[[plt.Axes, DatasetData, bool], None]:
    functions = [
        panel_spatial,
        panel_domains,
        panel_membership,
        panel_base_graph,
        panel_evidence_audit,
        panel_components,
        panel_final,
    ]
    return functions[index]


def save_figure(
    fig: plt.Figure,
    stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        path = stem.with_suffix(f".{fmt}")
        kwargs = {"bbox_inches": "tight", "facecolor": "white"}
        if fmt.lower() == "png":
            kwargs["dpi"] = dpi
        fig.savefig(path, **kwargs)
        written.append(path)
    plt.close(fig)
    return written


def spatial_aspect(data: DatasetData) -> float:
    width = max(data.xlim[1] - data.xlim[0], EPS)
    height = max(data.ylim[1] - data.ylim[0], EPS)
    return float(np.clip(height / width, 0.35, 1.65))


def make_single_stage(
    data: DatasetData,
    index: int,
    stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[Path]:
    aspect = spatial_aspect(data)
    fig, ax = plt.subplots(figsize=(8.4, 1.0 + 7.0 * aspect))
    prepare_axis(ax, data, STAGE_SPECS[index][1])
    panel_function(index)(ax, data, True)
    fig.subplots_adjust(left=0.02, right=0.985, top=0.92, bottom=0.03)
    return save_figure(fig, stem, formats, dpi)


def make_dataset_overview(
    data: DatasetData,
    dataset_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[Path]:
    aspect = spatial_aspect(data)
    height = 1.9 + 5.8 * aspect
    fig, axes = plt.subplots(1, 6, figsize=(30.5, height), squeeze=False)
    functions = [
        panel_domains,
        panel_membership,
        panel_base_graph,
        panel_evidence_audit,
        panel_components,
        panel_final,
    ]
    for ax, title, fn in zip(axes[0], OVERVIEW_TITLES, functions):
        prepare_axis(ax, data, title)
        fn(ax, data, True)
    fig.suptitle(
        f"{data.display_name} — formal v7.4.7 relation-aware NicheForest construction",
        fontsize=16,
        weight="bold",
        y=0.995,
    )
    fig.subplots_adjust(left=0.012, right=0.995, top=0.88, bottom=0.03, wspace=0.08)
    return save_figure(
        fig,
        dataset_dir / f"{data.name}_construction_overview",
        formats,
        dpi,
    )


def make_root_panel(
    data: DatasetData,
    root: str,
    title: str,
    drawer: Callable[[plt.Axes], None],
    stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[Path]:
    fig, ax = plt.subplots(figsize=(8.4, 1.0 + 7.0 * spatial_aspect(data)))
    prepare_axis(ax, data, title)
    drawer(ax)
    fig.subplots_adjust(left=0.02, right=0.985, top=0.92, bottom=0.03)
    return save_figure(fig, stem, formats, dpi)


def make_root_overview(
    data: DatasetData,
    root: str,
    root_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[Path]:
    panels = [
        ("A  Exact anchors + Markov membership", lambda ax: panel_membership(ax, data, True, root)),
        ("B  BASE_ONLY root-supported graph", lambda ax: panel_base_graph(ax, data, True, root)),
        ("C  Evidence-semantics audit", lambda ax: panel_evidence_audit(ax, data, True, root)),
        ("D  All connected components retained", lambda ax: panel_components(ax, data, True, root)),
        ("E  Final focal MSTs in forest context", lambda ax: panel_final(ax, data, True, root)),
        ("F  Formal construction audit", lambda ax: panel_root_audit(ax, data, root, True)),
    ]
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(16.6, 1.8 + 10.5 * spatial_aspect(data)),
        squeeze=False,
    )
    for ax, (title, drawer) in zip(axes.flat, panels):
        prepare_axis(ax, data, title)
        drawer(ax)
    fig.suptitle(
        f"{data.display_name} — root {root}: formal relation-aware construction",
        fontsize=15,
        weight="bold",
        y=0.995,
    )
    fig.subplots_adjust(left=0.025, right=0.985, top=0.94, bottom=0.035, wspace=0.10, hspace=0.16)
    return save_figure(
        fig,
        root_dir / f"{root}_construction_overview",
        formats,
        dpi,
    )


def make_component_atlas(
    data: DatasetData,
    dataset_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[Path]:
    n = len(data.roots)
    cols = min(2, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(8.1 * cols, 0.9 + rows * 6.8 * spatial_aspect(data)),
        squeeze=False,
    )
    for ax, root in zip(axes.flat, data.roots):
        prepare_axis(ax, data, f"Root {root}: all components retained")
        panel_components(ax, data, True, root)
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle(
        f"{data.display_name} — spatial atlas of formal root-specific components",
        fontsize=15,
        weight="bold",
        y=0.995,
    )
    fig.subplots_adjust(left=0.03, right=0.985, top=0.93, bottom=0.04, wspace=0.10, hspace=0.14)
    return save_figure(
        fig,
        dataset_dir / "component_atlas" / f"{data.name}_root_component_atlas",
        formats,
        dpi,
    )


def write_dataset_readme(data: DatasetData, dataset_dir: Path) -> None:
    lines = [
        f"# {data.display_name}: formal v7.4.7 relation-aware construction visualization",
        "",
        "These figures reproduce the legacy CB_figure visual grammar using only the",
        "formal v7.4.7 exact-anchor relation-aware outputs. They do not alter or re-infer the tree.",
        "",
        "## Stage mapping",
        "",
        "- 01: raw spatial slice and metacell centroids.",
        "- 02B: biological domains from biological_node_domains.csv, projected through the exact cell-to-metacell mapping.",
        "- 03: exact cluster-to-metacell weighted anchors and fixed-boundary Markov A_sharp membership.",
        "- 04: BASE_ONLY root-supported candidate graph.",
        "- 05: formal evidence semantics: input-ineligible, eligible-but-unsupported, and BASE_PASS. CMI/stability/similarity remain diagnostic only.",
        "- 06: all root-specific connected components retained; no component filtering.",
        "- 07: a relation-aware minimum spanning tree inside every retained component.",
        "",
        "## Root marker",
        "",
        "Every colored circle is an exact anchor from ROOT_ANCHOR_SETS.csv. The star is",
        "the highest-mass member of that exact anchor set; it is never a projected or",
        "historical proxy root.",
        "",
        "## Important interpretation",
        "",
        "Components are structural candidates, not automatically biological trajectories.",
        "The final topology is undirected. Direction/orientation is a separate downstream",
        "candidate layer and is intentionally not mixed into this construction figure.",
        "",
        "Collision, promotion, and inhibition affect only the component-internal MST",
        "cost. They do not change exact roots, Markov membership, BASE_ONLY eligibility,",
        "support-node universes, or component membership.",
    ]
    (dataset_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_dataset_package(
    bundle: Path,
    results_root: Path,
    output: Path,
    name: str,
    formats: Sequence[str],
    dpi: int,
    max_cells: int,
    resume: bool,
) -> dict[str, object]:
    started = time.time()
    dataset_dir = output / ("_supplementary" if name == "GSE" else "") / name
    status_path = dataset_dir / "STATUS.json"
    if resume and status_path.is_file():
        old = json.loads(status_path.read_text(encoding="utf-8"))
        if old.get("status") == "complete":
            return old

    dataset_dir.mkdir(parents=True, exist_ok=True)
    status_path.write_text(
        json.dumps({"dataset": name, "status": "running"}, indent=2),
        encoding="utf-8",
    )
    written: list[Path] = []
    try:
        data = load_dataset(bundle, name, max_cells, results_root)
        stages = dataset_dir / "stages"
        for index, (stem, _) in enumerate(STAGE_SPECS):
            written += make_single_stage(
                data, index, stages / stem, formats, dpi
            )
        written += make_dataset_overview(data, dataset_dir, formats, dpi)
        written += make_component_atlas(data, dataset_dir, formats, dpi)

        root_manifest = []
        for root in data.roots:
            root_dir = dataset_dir / f"root_{root}"
            specs = [
                (
                    "01_exact_anchor_markov_membership",
                    f"{root} · exact anchors + Markov membership",
                    lambda ax, r=root: panel_membership(ax, data, True, r),
                ),
                (
                    "02_base_only_root_supported_graph",
                    f"{root} · BASE_ONLY root-supported graph",
                    lambda ax, r=root: panel_base_graph(ax, data, True, r),
                ),
                (
                    "03_evidence_semantics_audit",
                    f"{root} · evidence-semantics audit",
                    lambda ax, r=root: panel_evidence_audit(ax, data, True, r),
                ),
                (
                    "04_all_components_retained",
                    f"{root} · all connected components retained",
                    lambda ax, r=root: panel_components(ax, data, True, r),
                ),
                (
                    "05_final_mst_in_forest_context",
                    f"{root} · final focal MSTs in forest context",
                    lambda ax, r=root: panel_final(ax, data, True, r),
                ),
                (
                    "06_frozen_construction_audit",
                    f"{root} · formal construction audit",
                    lambda ax, r=root: panel_root_audit(ax, data, r, True),
                ),
            ]
            for stem, title, drawer in specs:
                written += make_root_panel(
                    data, root, title, drawer, root_dir / stem, formats, dpi
                )
            written += make_root_overview(data, root, root_dir, formats, dpi)
            formal = data.detail[data.detail["root_cluster"].astype(str) == root]
            root_manifest.append(
                {
                    "root": root,
                    "n_exact_anchors": int((data.anchors["root_cluster"] == root).sum()),
                    "n_components": len(formal),
                    "n_base_pass_edges": len(data.supported_edges[root]),
                    "n_mst_edges": int((data.mst["root_cluster"].astype(str) == root).sum()),
                }
            )

        pd.DataFrame(root_manifest).to_csv(
            dataset_dir / "root_construction_manifest.csv", index=False
        )
        (dataset_dir / "topology_audit.json").write_text(
            json.dumps(data.audit, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        write_dataset_readme(data, dataset_dir)
        result = {
            "dataset": name,
            "status": "complete",
            "elapsed_seconds": round(time.time() - started, 3),
            "n_files": len(written),
            "formats": list(formats),
            "figure_manifest_hash": figure_hash(written),
            **{k: v for k, v in data.audit.items() if k != "topology_validation"},
        }
    except Exception as exc:
        result = {
            "dataset": name,
            "status": "failed",
            "elapsed_seconds": round(time.time() - started, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }
    status_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result


def write_root_readme(output: Path) -> None:
    text = """# Formal v7.4.7 relation-aware construction-process figures

This package visually reproduces the legacy `CB_figure` layout using the latest
formal all7 NicheForest results. The old figures are a style reference only.

The formal method uses exact weighted anchors, fixed-boundary Markov membership,
BASE_ONLY support, retention of every connected component, and relation-aware
component-internal MST costs. Collision, promotion, and inhibition are displayed
in a separate relationship package and never act as hard edge deletion.

Main datasets are stored at `<dataset>/`. Pooled GSE is under
`_supplementary/GSE/`. Each dataset contains seven editable stage figures, a
six-panel overview, one 2x3 audit per root, and a root-component atlas.

The colored star always marks the highest-mass metacell in the formal exact
anchor set. It never denotes a historical proxy or a free spatial projection.

The figures do not assert trajectory direction. Frozen structural components are
structural candidates; biological interpretation and orientation are downstream
layers.
"""
    (output / "README.md").write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("NicheForest_v7_4_6_all7_reproduction_bundle"),
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("outputs/v7_4_7_0_all7_relation_aware_FINAL/trees"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/CB_figure_v7_4_7_relation_aware_FINAL"),
    )
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--formats", nargs="+", default=["png", "pdf", "svg"])
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--max-background-cells", type=int, default=35000)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_style()
    bundle = args.bundle.resolve()
    results_root = args.results_root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_root_readme(output)

    statuses = []
    for name in args.datasets:
        print(f"[START] {name}", flush=True)
        status = make_dataset_package(
            bundle,
            results_root,
            output,
            name,
            [str(x).lower() for x in args.formats],
            args.dpi,
            args.max_background_cells,
            args.resume,
        )
        statuses.append(status)
        print(f"[{status['status'].upper()}] {name} {status.get('elapsed_seconds', 0)}s", flush=True)
        pd.DataFrame(statuses).to_csv(output / "construction_process_manifest.csv", index=False)

    all_complete = all(item.get("status") == "complete" for item in statuses)
    final = {
        "status": "complete" if all_complete else "partial",
        "datasets": statuses,
        "method": "v7.4.7 all7 exact-cluster-anchor relation-aware FINAL",
        "old_cb_figure_used_as_style_only": True,
    }
    (output / "FINAL_STATUS.json").write_text(
        json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[FINAL] COMPLETE" if all_complete else "[FINAL] PARTIAL", flush=True)
    return 0 if all_complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
