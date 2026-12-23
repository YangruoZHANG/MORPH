#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
CMI-E visualization v8 for CASCAT-MR-CMI-E-Gate.

This script creates publication-style CMI-E diagnostic figures using:
1) a cluster-UMAP background,
2) CMI-E edge evidence (raw vs env-adjusted dependency),
3) environment-drop summaries,
4) root-wise label summaries,
5) edge-evidence heatmaps.

Recommended usage
-----------------
python algorithm\可视化\make_cmi_e_visualization.py ^
  --project-root D:\桌面\BASE_CASCAT ^
  --final-root D:\桌面\BASE_CASCAT\outputs\outputs ^
  --datasets GSE

python algorithm\可视化\make_cmi_e_visualization.py ^
  --project-root D:\桌面\BASE_CASCAT ^
  --final-root D:\桌面\BASE_CASCAT\outputs\outputs ^
  --datasets all
"""
from __future__ import annotations

import argparse
import importlib
import math
import sys
import traceback
from pathlib import Path
from types import ModuleType
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd


DISPLAY_NAMES = {
    "GSE": "GSE",
    "GSE193460": "GSE193460",
    "GSE245582": "GSE245582",
    "xenium_breast": "Xenium Breast",
    "xenium_lung": "Xenium Lung",
    "xenium_melanoma": "Xenium Melanoma",
    "xenium_pancreatic": "Xenium Pancreatic",
}
DEFAULT_DATASETS = list(DISPLAY_NAMES.keys())

INK = "#1A1D21"
MUTED = "#5E6670"
LIGHT_BORDER = "#D6DADF"

STABLE = "#2F7F5F"
CONFOUNDED = "#C4543C"
CONFLICT = "#7E57A2"
WEAK = "#9AA3AF"
ORIGINAL_EDGE = "#B6BEC8"

ROOT_COLORS = [
    "#D1495B",
    "#2E5EAA",
    "#3E8E68",
    "#8A5FA2",
    "#D9843B",
    "#3C8FA8",
    "#C06C84",
    "#6C757D",
]


def root_color(k: int) -> str:
    return ROOT_COLORS[int(k) % len(ROOT_COLORS)]


def evidence_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "cmie_heat",
        ["#F7FBFF", "#D5E4F2", "#A8C4E0", "#6E97BF", "#355E8B", "#17385D"],
    )


def final_root_dir(root: Path) -> Path:
    candidates = [
        root,
        root / "outputs" / "final_all7_metacell_trees_20260628",
        root / "outputs" / "outputs",
        root / "final_all7_metacell_trees_20260628",
    ]
    for cand in candidates:
        if (cand / "trees_v6_cmi_e").is_dir() or (cand / "trees").is_dir():
            return cand
    raise FileNotFoundError("No final tree root found. Tried: " + ", ".join(str(x) for x in candidates))


def run_dir_path(root: Path, dataset: str) -> Path:
    base = final_root_dir(root)
    primary = base / "trees_v6_cmi_e" / f"{dataset}_metacell"
    fallback = base / "trees" / f"{dataset}_metacell"
    if primary.is_dir():
        return primary
    if fallback.is_dir():
        return fallback
    raise FileNotFoundError(f"No run directory found for {dataset}")


def setup_project_imports(project_root: Path) -> None:
    algorithm_root = project_root / "algorithm"
    for p in [project_root, algorithm_root, algorithm_root / "建树", algorithm_root / "可视化", algorithm_root / "标签"]:
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def load_cluster_modules(project_root: Path) -> tuple[ModuleType, ModuleType]:
    setup_project_imports(project_root)
    from cb_reference_cluster_cache import install_frozen_cluster_loader, prepare_numba_cache
    prepare_numba_cache(project_root)
    latent_mod = importlib.import_module("make_spatial_latent_case_series")
    cluster_mod = importlib.import_module("run_all_cb_cluster_umap_and_visualization_all7_auto_k_detailed_v2")
    install_frozen_cluster_loader(cluster_mod, project_root)
    return latent_mod, cluster_mod


def parse_dataset_arg(values: list[str]) -> list[str]:
    tokens: list[str] = []
    for value in values:
        if str(value).lower() == "all":
            return DEFAULT_DATASETS.copy()
        for part in str(value).split(","):
            part = part.strip()
            if part:
                tokens.append(part)
    out: list[str] = []
    for x in tokens:
        if x not in out:
            out.append(x)
    return out


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_csv_if_exists(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def load_roots_meta(run_dir: Path, cmi: pd.DataFrame) -> pd.DataFrame:
    """Load root metadata robustly across old/new pipeline outputs.

    Some runs have resolved_roots.csv without root_index. In that case, infer the
    root index from the CMI-E table when available. If it is still unavailable,
    keep root_index as NaN rather than failing; root stars will simply not be
    drawn, while all other CMI-E panels remain valid.
    """
    roots = read_csv_if_exists(run_dir / "resolved_roots.csv")

    if roots.empty and "root_pos" in cmi.columns:
        cols = [c for c in ["root_pos", "root_index", "root_id"] if c in cmi.columns]
        roots = cmi[cols].drop_duplicates("root_pos").copy() if cols else pd.DataFrame()

    if roots.empty:
        positions = sorted(pd.to_numeric(cmi.get("root_pos", pd.Series(dtype=float)), errors="coerce").dropna().astype(int).unique().tolist())
        roots = pd.DataFrame({"root_pos": positions})

    roots = roots.copy()

    if "root_pos" not in roots.columns:
        roots["root_pos"] = np.arange(len(roots), dtype=int)
    roots["root_pos"] = pd.to_numeric(roots["root_pos"], errors="coerce").astype("Int64")

    # Try direct aliases inside resolved_roots.csv.
    if "root_index" not in roots.columns:
        for col in ["root_node", "node_index", "node_id", "obs_index", "root_obs_index", "metacell_index"]:
            if col in roots.columns:
                roots["root_index"] = pd.to_numeric(roots[col], errors="coerce")
                break

    # Infer from CMI-E table when the run exported root_index there.
    if "root_index" not in roots.columns and {"root_pos", "root_index"}.issubset(cmi.columns):
        lookup = (
            cmi[["root_pos", "root_index"]]
            .dropna()
            .drop_duplicates("root_pos")
            .assign(root_pos=lambda d: pd.to_numeric(d["root_pos"], errors="coerce").astype("Int64"))
        )
        roots = roots.merge(lookup, on="root_pos", how="left")

    if "root_index" not in roots.columns:
        roots["root_index"] = np.nan

    if "root_id" not in roots.columns:
        for col in ["root_name", "resolved_obs_name", "node_name", "metacell_name", "root_node_name"]:
            if col in roots.columns:
                roots["root_id"] = roots[col].astype(str)
                break

    if "root_id" not in roots.columns:
        roots["root_id"] = roots["root_pos"].map(lambda x: f"R{int(x)}" if pd.notna(x) else "R?")

    roots["root_pos"] = pd.to_numeric(roots["root_pos"], errors="coerce")
    roots = roots.dropna(subset=["root_pos"]).copy()
    roots["root_pos"] = roots["root_pos"].astype(int)
    roots["root_index"] = pd.to_numeric(roots["root_index"], errors="coerce")
    roots["root_id"] = roots["root_id"].astype(str)

    return roots[["root_pos", "root_index", "root_id"]].drop_duplicates("root_pos").sort_values("root_pos").reset_index(drop=True)



def classify_cmie(label: Any) -> str:
    value = str(label).lower()
    if "cross_root" in value or "conflict" in value:
        return "cross_root_conflict"
    if "stable" in value or ("support" in value and "weak" not in value):
        return "stable_support"
    if "confound" in value or "explained" in value:
        return "environment_confounded"
    return "weak_or_ambiguous"


def class_color(label: str) -> str:
    return {
        "stable_support": STABLE,
        "environment_confounded": CONFOUNDED,
        "cross_root_conflict": CONFLICT,
        "weak_or_ambiguous": WEAK,
    }[label]


def class_order(label: str) -> int:
    return {
        "weak_or_ambiguous": 0,
        "environment_confounded": 1,
        "cross_root_conflict": 2,
        "stable_support": 3,
    }.get(label, 0)


def nice_class_name(label: str) -> str:
    return {
        "stable_support": "stable support",
        "environment_confounded": "environment confounded",
        "cross_root_conflict": "cross-root conflict",
        "weak_or_ambiguous": "weak / ambiguous",
    }.get(label, label)


def load_cmi_table(run_dir: Path) -> pd.DataFrame:
    cmi = read_csv_if_exists(run_dir / "cmi_e_edge_evidence.csv")
    if cmi.empty:
        cmi = read_csv_if_exists(run_dir / "cmi_e_edge_support.csv")
    if cmi.empty:
        raise FileNotFoundError(f"No CMI-E edge evidence found in {run_dir}")
    # Standardize columns
    for col in ["source", "target", "root_pos", "root_index"]:
        if col in cmi.columns:
            cmi[col] = pd.to_numeric(cmi[col], errors="coerce")
    for col in [
        "cmi_raw", "cmi_env", "cmi_raw_corr", "cmi_env_corr",
        "cmi_e_raw", "cmi_e_corr", "cmi_env_drop", "cmi_env_trust",
        "cmi_env_conflict", "cmi_raw_support", "cmi_env_support",
        "cmi_e_support", "root_membership_gap", "n_env_bins_actual",
    ]:
        if col in cmi.columns:
            cmi[col] = pd.to_numeric(cmi[col], errors="coerce")
    if "source_name" not in cmi.columns and "source" in cmi.columns:
        cmi["source_name"] = cmi["source"].map(lambda x: f"MC_{int(x):05d}" if pd.notna(x) else "")
    if "target_name" not in cmi.columns and "target" in cmi.columns:
        cmi["target_name"] = cmi["target"].map(lambda x: f"MC_{int(x):05d}" if pd.notna(x) else "")
    if "cmi_e_edge_label" not in cmi.columns:
        cmi["cmi_e_edge_label"] = "weak_or_ambiguous"
    cmi["_class"] = cmi["cmi_e_edge_label"].map(classify_cmie)
    if "cmi_env_drop" not in cmi.columns:
        cmi["cmi_env_drop"] = 0.0
    if "cmi_env_trust" not in cmi.columns:
        cmi["cmi_env_trust"] = 0.0
    if "cmi_env_conflict" not in cmi.columns:
        cmi["cmi_env_conflict"] = 0.0
    if "cmi_raw" not in cmi.columns and "cmi_e_raw" in cmi.columns:
        cmi["cmi_raw"] = cmi["cmi_e_raw"]
    if "cmi_env" not in cmi.columns and "cmi_e_support" in cmi.columns:
        cmi["cmi_env"] = cmi["cmi_e_support"]
    return cmi.reset_index(drop=True)


def setup_cluster_projection(
    project_root: Path,
    final_root: Path,
    dataset: str,
    args: argparse.Namespace,
) -> tuple[dict[str, Any] | None, np.ndarray | None, pd.DataFrame]:
    latent_mod, cluster_mod = load_cluster_modules(project_root)
    try:
        cluster_mod.FINAL_ROOT_OVERRIDE = final_root
    except Exception:
        pass

    cluster_spec_raw = str(args.cluster_n_clusters).strip().lower()
    cluster_spec = None if cluster_spec_raw in {"auto", "none", ""} else int(cluster_spec_raw)

    cluster_data = cluster_mod.load_cluster_inputs(
        project_root,
        dataset,
        cluster_spec,
        latent_mod,
        int(args.cluster_min_clusters),
        int(args.cluster_max_clusters),
        int(args.random_state),
    )
    cluster_labels = np.asarray(cluster_data["labels"], dtype=int)
    n_clusters = int(np.nanmax(cluster_labels)) + 1 if len(cluster_labels) else 0
    cluster_colors = cluster_mod.get_cluster_colors(n_clusters)

    dense_root = Path(args.dense_root)
    projection = cluster_mod.load_umap_projection_for_dataset(project_root, dense_root, dataset, cluster_labels)

    meta_coords = None
    if projection is not None and "source" in projection:
        source = Path(projection["source"])
        frame = pd.read_csv(source, usecols=lambda c: c in {"metacell", "umap_1", "umap_2"})
        n_meta = len(cluster_labels)
        meta_index = cluster_mod.normalize_metacell_indices(frame["metacell"], n_meta)
        coords = frame[["umap_1", "umap_2"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        valid = (meta_index >= 0) & (meta_index < n_meta) & np.isfinite(coords).all(axis=1)
        temp = pd.DataFrame(
            {"meta_index": meta_index[valid], "umap_1": coords[valid, 0], "umap_2": coords[valid, 1]}
        )
        meta_coords = (
            temp.groupby("meta_index", as_index=True)[["umap_1", "umap_2"]]
            .mean()
            .reindex(range(n_meta))
            .to_numpy(float)
        )

    projection = dict(projection) if projection is not None else None
    if projection is not None:
        projection["_cluster_colors"] = list(cluster_colors)
    return projection, meta_coords, cluster_data["meta"]


def draw_cluster_background(ax: plt.Axes, projection: dict[str, Any] | None, alpha: float = 0.24) -> None:
    ax.set_facecolor("white")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(LIGHT_BORDER)
        spine.set_linewidth(0.75)
    if projection is None:
        ax.text(0.5, 0.5, "No UMAP background found", ha="center", va="center", transform=ax.transAxes, fontsize=8, color=MUTED)
        return

    cluster_colors = list(projection.get("_cluster_colors", []))
    coords = np.asarray(projection["coords"], dtype=float)
    labels = np.asarray(projection["labels"], dtype=int)
    valid = np.isfinite(coords).all(axis=1) & (labels >= 0) & (labels < len(cluster_colors))
    coords = coords[valid]
    labels = labels[valid]
    if len(coords) == 0:
        return

    x, y = coords[:, 0], coords[:, 1]
    dx = np.nanpercentile(x, 98) - np.nanpercentile(x, 2)
    dy = np.nanpercentile(y, 98) - np.nanpercentile(y, 2)
    ax.set_xlim(np.nanpercentile(x, 2) - 0.08 * dx, np.nanpercentile(x, 98) + 0.08 * dx)
    ax.set_ylim(np.nanpercentile(y, 2) - 0.08 * dy, np.nanpercentile(y, 98) + 0.08 * dy)
    ax.set_aspect("equal", adjustable="box")

    rng = np.random.default_rng(20260706)
    max_per_cluster = 6500
    for cluster in range(len(cluster_colors)):
        idx = np.flatnonzero(labels == cluster)
        if len(idx) > max_per_cluster:
            idx = rng.choice(idx, size=max_per_cluster, replace=False)
        if len(idx) == 0:
            continue
        ax.scatter(
            coords[idx, 0],
            coords[idx, 1],
            s=0.18,
            c=cluster_colors[cluster],
            alpha=alpha,
            linewidths=0,
            rasterized=True,
            zorder=0,
        )


def draw_roots(ax: plt.Axes, meta_coords: np.ndarray | None, roots_meta: pd.DataFrame) -> None:
    if meta_coords is None or roots_meta.empty:
        return
    for _, row in roots_meta.iterrows():
        idx = int(row["root_index"]) if pd.notna(row["root_index"]) else -1
        if idx < 0 or idx >= len(meta_coords) or not np.isfinite(meta_coords[idx]).all():
            continue
        ax.scatter(
            meta_coords[idx, 0],
            meta_coords[idx, 1],
            s=82,
            marker="*",
            c=root_color(int(row["root_pos"])),
            edgecolors="black",
            linewidths=0.7,
            zorder=5,
        )


def build_overlay_subset(cmi: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Select a compact, informative subset of CMI-E edges for figure overlays.

    v3 uses class-specific caps rather than one shared cap. This prevents the
    environment-confounded class from visually dominating the manifold panel.
    """
    table = cmi.copy()
    table["plot_score"] = np.maximum.reduce([
        table.get("cmi_env_trust", pd.Series(0.0, index=table.index)).fillna(0).to_numpy(float),
        table.get("cmi_env_drop", pd.Series(0.0, index=table.index)).fillna(0).to_numpy(float),
        table.get("cmi_env_conflict", pd.Series(0.0, index=table.index)).fillna(0).to_numpy(float),
    ])
    caps = {
        "stable_support": int(args.overlay_stable_per_root),
        "environment_confounded": int(args.overlay_confounded_per_root),
        "cross_root_conflict": int(args.overlay_conflict_per_root),
    }

    out_parts: list[pd.DataFrame] = []
    for cls, cap in caps.items():
        if cap <= 0:
            continue
        sub = table[table["_class"] == cls].copy()
        if sub.empty:
            continue
        if "root_pos" in sub.columns:
            chunks = []
            for _, chunk in sub.groupby("root_pos"):
                chunks.append(chunk.sort_values("plot_score", ascending=False).head(cap))
            sub = pd.concat(chunks, axis=0) if chunks else sub.head(0)
        else:
            sub = sub.sort_values("plot_score", ascending=False).head(cap)
        out_parts.append(sub)

    if bool(args.show_neutral):
        neutral = table[table["_class"] == "weak_or_ambiguous"].copy()
        neutral = neutral.sort_values("plot_score", ascending=False).head(int(args.overlay_neutral_edges))
        out_parts.append(neutral)

    if not out_parts:
        return table.head(0)

    out = pd.concat(out_parts, axis=0)
    subset_cols = [c for c in ["root_pos", "source", "target", "_class"] if c in out.columns]
    if subset_cols:
        out = out.drop_duplicates(subset=subset_cols)
    return out


def build_overlay_subset_for_classes(cmi: pd.DataFrame, classes: list[str], args: argparse.Namespace) -> pd.DataFrame:
    """Return a compact overlay subset restricted to selected classes."""
    all_subset = build_overlay_subset(cmi, args)
    if all_subset.empty:
        return all_subset
    return all_subset[all_subset["_class"].isin(classes)].copy()



def plot_edge_overlay(
    ax: plt.Axes,
    projection: dict[str, Any] | None,
    meta_coords: np.ndarray | None,
    roots_meta: pd.DataFrame,
    cmi: pd.DataFrame,
    title: str = "CMI-E edge evidence on cluster UMAP",
    show_legend: bool = True,
) -> None:
    draw_cluster_background(ax, projection, alpha=0.23)
    if meta_coords is None:
        ax.text(0.5, 0.5, "No metacell UMAP coordinates found", transform=ax.transAxes, ha="center", va="center", color=MUTED)
        ax.set_title(title, loc="left", pad=7)
        return
    if cmi.empty:
        ax.text(0.5, 0.5, "No selected CMI-E edges", transform=ax.transAxes, ha="center", va="center", color=MUTED, fontsize=8)
        draw_roots(ax, meta_coords, roots_meta)
        ax.set_title(title, loc="left", pad=7)
        return

    draw_order = {"weak_or_ambiguous": 0, "environment_confounded": 1, "cross_root_conflict": 2, "stable_support": 3}
    rows = sorted(cmi.to_dict("records"), key=lambda d: draw_order.get(d.get("_class", "weak_or_ambiguous"), 0))
    for row in rows:
        i = int(row["source"]) if pd.notna(row.get("source")) else -1
        j = int(row["target"]) if pd.notna(row.get("target")) else -1
        if i < 0 or j < 0 or i >= len(meta_coords) or j >= len(meta_coords):
            continue
        if not np.isfinite(meta_coords[[i, j], :]).all():
            continue

        cls = row.get("_class", "weak_or_ambiguous")
        color = class_color(cls)
        lw = 0.55
        alpha = 0.32
        linestyle = "-"
        if cls == "stable_support":
            lw = 1.25 + 1.8 * float(row.get("cmi_env_trust", 0.0) or 0.0)
            alpha = 0.92
        elif cls == "environment_confounded":
            lw = 1.05 + 1.35 * float(row.get("cmi_env_drop", 0.0) or 0.0)
            alpha = 0.82
            linestyle = "--"
        elif cls == "cross_root_conflict":
            lw = 1.05 + 1.35 * float(row.get("cmi_env_conflict", 0.0) or 0.0)
            alpha = 0.88
            linestyle = "-."
        ax.plot(
            [meta_coords[i, 0], meta_coords[j, 0]],
            [meta_coords[i, 1], meta_coords[j, 1]],
            color=color,
            lw=lw,
            alpha=alpha,
            linestyle=linestyle,
            solid_capstyle="round",
            zorder=2 if cls == "weak_or_ambiguous" else 3,
        )

    draw_roots(ax, meta_coords, roots_meta)
    if show_legend:
        present = set(cmi["_class"].dropna().astype(str).tolist())
        legend_handles = []
        if "stable_support" in present:
            legend_handles.append(Line2D([0], [0], color=STABLE, lw=2.2, label="stable support"))
        if "environment_confounded" in present:
            legend_handles.append(Line2D([0], [0], color=CONFOUNDED, lw=2.2, linestyle="--", label="environment confounded"))
        if "cross_root_conflict" in present:
            legend_handles.append(Line2D([0], [0], color=CONFLICT, lw=2.2, linestyle="-.", label="cross-root conflict"))
        if "weak_or_ambiguous" in present:
            legend_handles.append(Line2D([0], [0], color=WEAK, lw=1.6, label="weak / ambiguous"))
        if legend_handles:
            ax.legend(
                handles=legend_handles,
                loc="upper right",
                frameon=True,
                facecolor="white",
                edgecolor=LIGHT_BORDER,
                framealpha=0.96,
                fontsize=6.2,
                borderpad=0.32,
            )
    ax.set_title(title, loc="left", pad=7)


def canonical_edge_key_frame(df: pd.DataFrame) -> pd.Series:
    """Undirected source-target key for de-duplicating candidate edges."""
    src = pd.to_numeric(df["source"], errors="coerce").astype("Int64")
    tgt = pd.to_numeric(df["target"], errors="coerce").astype("Int64")
    lo = np.minimum(src.astype(float), tgt.astype(float)).astype("Int64")
    hi = np.maximum(src.astype(float), tgt.astype(float)).astype("Int64")
    return lo.astype(str) + "__" + hi.astype(str)


def collapse_candidate_edges(cmi_all: pd.DataFrame) -> pd.DataFrame:
    """Collapse root-specific CMI-E rows to one visual candidate edge.

    CMI-E is root-specific, so the same source-target pair can appear once per
    root. The candidate-graph background should not draw duplicate grey lines.
    This function keeps one row per undirected source-target pair and attaches
    the strongest CMI-E evidence across roots as plotting metadata.
    """
    if cmi_all.empty or not {"source", "target"}.issubset(cmi_all.columns):
        return cmi_all.head(0).copy()

    table = cmi_all.copy()
    table["_edge_key"] = canonical_edge_key_frame(table)
    for col in ["cmi_env_trust", "cmi_env_drop", "cmi_env_conflict", "cmi_raw", "cmi_env"]:
        if col not in table.columns:
            table[col] = 0.0
        table[col] = pd.to_numeric(table[col], errors="coerce").fillna(0.0)
    table["_changed_score"] = np.maximum.reduce([
        table["cmi_env_trust"].to_numpy(float),
        table["cmi_env_drop"].to_numpy(float),
        table["cmi_env_conflict"].to_numpy(float),
    ])
    table["_class_rank"] = table["_class"].map(class_order).fillna(0).astype(int)

    rows = []
    for _, chunk in table.groupby("_edge_key", sort=False):
        # keep the strongest non-weak row if available, otherwise strongest weak row
        chunk = chunk.sort_values(["_class_rank", "_changed_score"], ascending=[False, False])
        row = chunk.iloc[0].copy()
        row["n_root_specific_rows"] = int(len(chunk))
        row["max_changed_score"] = float(chunk["_changed_score"].max())
        row["candidate_class_set"] = "|".join(sorted(chunk["_class"].dropna().astype(str).unique()))
        rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)


def sample_base_edges(cmi_all: pd.DataFrame, max_edges: int, seed: int = 20260706) -> pd.DataFrame:
    """Sample a de-duplicated candidate-graph background.

    All changed edges are retained. The remaining budget is filled with
    weak/ambiguous candidate edges sampled reproducibly. This gives a real
    original-candidate-graph context without letting grey edges overwhelm the
    CMI-E highlights.
    """
    table = collapse_candidate_edges(cmi_all)
    if table.empty:
        return table
    changed = table[table["_class"] != "weak_or_ambiguous"].copy()
    weak = table[table["_class"] == "weak_or_ambiguous"].copy()
    remaining = max(0, int(max_edges) - len(changed))
    if remaining > 0 and len(weak) > remaining:
        weak = weak.sample(n=remaining, random_state=int(seed))
    elif remaining <= 0:
        weak = weak.head(0)
    out = pd.concat([changed, weak], axis=0, ignore_index=True)
    if len(out) > max_edges:
        out = out.sort_values(["_class_rank", "max_changed_score"], ascending=[False, False]).head(max_edges)
    return out


def plot_edge_line_v5(
    ax: plt.Axes,
    meta_coords: np.ndarray,
    i: int,
    j: int,
    *,
    color: str,
    lw: float,
    alpha: float,
    linestyle: str = "-",
    zorder: int = 2,
    marker: str | None = None,
    marker_size: float = 18.0,
) -> None:
    """Draw one edge and optionally a midpoint marker."""
    if i < 0 or j < 0 or i >= len(meta_coords) or j >= len(meta_coords):
        return
    if not np.isfinite(meta_coords[[i, j], :]).all():
        return
    x = [meta_coords[i, 0], meta_coords[j, 0]]
    y = [meta_coords[i, 1], meta_coords[j, 1]]
    ax.plot(
        x,
        y,
        color=color,
        lw=lw,
        alpha=alpha,
        linestyle=linestyle,
        solid_capstyle="round",
        zorder=zorder,
    )
    if marker:
        ax.scatter(
            [(x[0] + x[1]) / 2.0],
            [(y[0] + y[1]) / 2.0],
            s=marker_size,
            marker=marker,
            c=color,
            edgecolors="white",
            linewidths=0.45,
            alpha=min(1.0, alpha + 0.05),
            zorder=zorder + 0.5,
        )


def plot_combined_candidate_overlay(
    ax: plt.Axes,
    projection: dict[str, Any] | None,
    meta_coords: np.ndarray | None,
    roots_meta: pd.DataFrame,
    cmi_all: pd.DataFrame,
    cmi_overlay: pd.DataFrame,
    title: str = "Candidate graph with CMI-E changes",
    show_legend: bool = True,
    max_base_edges: int = 900,
) -> None:
    """Candidate graph context + CMI-E edge changes.

    Visual encoding:
    - thin grey: original candidate graph context
    - green solid: environment-stable support
    - red dashed + midpoint triangle: environment-confounded edge
    - purple dash-dot + midpoint diamond: cross-root environmental conflict
    """
    draw_cluster_background(ax, projection, alpha=0.135)
    if meta_coords is None:
        ax.text(0.5, 0.5, "No metacell UMAP coordinates found", transform=ax.transAxes, ha="center", va="center", color=MUTED)
        ax.set_title(title, loc="left", pad=7)
        return

    # 1) original candidate graph, de-duplicated
    base = sample_base_edges(cmi_all, max_edges=max_base_edges)
    for row in base.to_dict("records"):
        i = int(row["source"]) if pd.notna(row.get("source")) else -1
        j = int(row["target"]) if pd.notna(row.get("target")) else -1
        plot_edge_line_v5(
            ax,
            meta_coords,
            i,
            j,
            color=ORIGINAL_EDGE,
            lw=0.42,
            alpha=0.20,
            linestyle="-",
            zorder=1,
        )

    # 2) changed edges on top, de-duplicated for visual display
    overlay = cmi_overlay[cmi_overlay["_class"] != "weak_or_ambiguous"].copy()
    if not overlay.empty:
        overlay = collapse_candidate_edges(overlay)
    draw_order = {"environment_confounded": 1, "cross_root_conflict": 2, "stable_support": 3}
    rows = sorted(overlay.to_dict("records"), key=lambda d: draw_order.get(d.get("_class", "environment_confounded"), 0))

    for row in rows:
        i = int(row["source"]) if pd.notna(row.get("source")) else -1
        j = int(row["target"]) if pd.notna(row.get("target")) else -1
        cls = row.get("_class", "weak_or_ambiguous")
        if cls == "stable_support":
            plot_edge_line_v5(
                ax, meta_coords, i, j,
                color=STABLE,
                lw=1.55 + 1.75 * float(row.get("cmi_env_trust", 0.0) or 0.0),
                alpha=0.96,
                linestyle="-",
                zorder=4,
                marker="o",
                marker_size=23,
            )
        elif cls == "environment_confounded":
            plot_edge_line_v5(
                ax, meta_coords, i, j,
                color=CONFOUNDED,
                lw=1.15 + 1.15 * float(row.get("cmi_env_drop", 0.0) or 0.0),
                alpha=0.88,
                linestyle="--",
                zorder=3,
                marker="^",
                marker_size=21,
            )
        elif cls == "cross_root_conflict":
            plot_edge_line_v5(
                ax, meta_coords, i, j,
                color=CONFLICT,
                lw=1.20 + 1.20 * float(row.get("cmi_env_conflict", 0.0) or 0.0),
                alpha=0.90,
                linestyle="-.",
                zorder=3.5,
                marker="D",
                marker_size=20,
            )

    draw_roots(ax, meta_coords, roots_meta)

    if show_legend:
        stable_n = int((overlay["_class"] == "stable_support").sum()) if len(overlay) else 0
        conf_n = int((overlay["_class"] == "environment_confounded").sum()) if len(overlay) else 0
        conflict_n = int((overlay["_class"] == "cross_root_conflict").sum()) if len(overlay) else 0
        handles = [
            Line2D([0], [0], color=ORIGINAL_EDGE, lw=1.2, alpha=0.9, label=f"original candidate graph (shown n={len(base)})"),
            Line2D([0], [0], color=STABLE, lw=2.2, marker="o", markersize=4.5, label=f"stable support (n={stable_n})"),
            Line2D([0], [0], color=CONFOUNDED, lw=2.2, linestyle="--", marker="^", markersize=4.5, label=f"environment confounded (n={conf_n})"),
        ]
        if conflict_n > 0:
            handles.append(Line2D([0], [0], color=CONFLICT, lw=2.2, linestyle="-.", marker="D", markersize=4.3, label=f"cross-root conflict (n={conflict_n})"))
        ax.legend(handles=handles, loc="upper left", fontsize=6.6, frameon=True, facecolor="white", edgecolor=LIGHT_BORDER, framealpha=0.96)

    ax.set_title(title, loc="left", pad=7)



def sample_for_scatter(cmi: pd.DataFrame, max_points: int, seed: int) -> pd.DataFrame:
    """Sample CMI-E rows for raw-vs-env scatter while preserving rare classes."""
    if cmi is None or cmi.empty:
        return pd.DataFrame(columns=["cmi_raw", "cmi_env", "_class"])
    if len(cmi) <= int(max_points):
        return cmi.copy()

    rng = np.random.default_rng(int(seed))
    classes = ["stable_support", "environment_confounded", "cross_root_conflict", "weak_or_ambiguous"]
    # Reserve a minimum quota for rare informative classes, then fill from the remaining rows.
    min_quota = max(80, int(max_points * 0.10))
    selected_idx: list[int] = []

    for cls in classes:
        idx = cmi.index[cmi["_class"] == cls].to_numpy()
        if len(idx) == 0:
            continue
        take_n = min(len(idx), min_quota if cls != "weak_or_ambiguous" else max(0, int(max_points * 0.25)))
        if take_n > 0:
            selected_idx.extend(rng.choice(idx, size=take_n, replace=False).tolist())

    selected_idx = list(dict.fromkeys(selected_idx))
    remaining = int(max_points) - len(selected_idx)
    if remaining > 0:
        rest_idx = cmi.index.difference(selected_idx).to_numpy()
        if len(rest_idx) > 0:
            take_n = min(len(rest_idx), remaining)
            selected_idx.extend(rng.choice(rest_idx, size=take_n, replace=False).tolist())

    if len(selected_idx) > int(max_points):
        selected_idx = rng.choice(np.asarray(selected_idx), size=int(max_points), replace=False).tolist()

    return cmi.loc[selected_idx].copy()


def plot_raw_vs_env(ax: plt.Axes, cmi: pd.DataFrame, max_points: int, seed: int, title_prefix: str = "B") -> None:
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_color(LIGHT_BORDER)
        spine.set_linewidth(0.75)

    sample = sample_for_scatter(cmi, max_points=max_points, seed=seed)
    full_counts = cmi["_class"].value_counts().to_dict()

    for cls in ["weak_or_ambiguous", "environment_confounded", "cross_root_conflict", "stable_support"]:
        sub = sample[sample["_class"] == cls]
        if sub.empty:
            continue
        ax.scatter(
            sub["cmi_raw"],
            sub["cmi_env"],
            s=10 if cls == "weak_or_ambiguous" else 18,
            c=class_color(cls),
            alpha=0.30 if cls == "weak_or_ambiguous" else 0.78,
            edgecolors="none",
            label=f"{nice_class_name(cls)} (n={int(full_counts.get(cls, 0))})",
            rasterized=True,
        )

    lim_max = float(np.nanmax(np.r_[sample["cmi_raw"].to_numpy(float), sample["cmi_env"].to_numpy(float)])) if len(sample) else 1.0
    lim_max = max(lim_max, 1e-3)
    ax.plot([0, lim_max], [0, lim_max], color="#404040", lw=0.9, linestyle=":")
    ax.fill_between([0, lim_max], [0, 0], [0, lim_max], color=CONFOUNDED, alpha=0.045, linewidth=0)
    ax.set_xlim(0, lim_max * 1.03)
    ax.set_ylim(0, lim_max * 1.03)
    ax.set_xlabel("raw root-conditioned dependency", fontsize=7)
    ax.set_ylabel("environment-adjusted dependency", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.text(0.06, 0.88, "env-stable\nnear diagonal", transform=ax.transAxes, fontsize=6.2, color=STABLE, ha="left", va="top")
    ax.text(0.60, 0.12, "environment\nexplained drop", transform=ax.transAxes, fontsize=6.2, color=CONFOUNDED, ha="left", va="bottom")
    ax.legend(loc="lower right", fontsize=5.8, frameon=True, facecolor="white", edgecolor=LIGHT_BORDER, framealpha=0.94)
    ax.set_title(f"{title_prefix}  Raw vs environment-adjusted dependency", loc="left", pad=7)



def plot_drop_distribution(ax: plt.Axes, cmi: pd.DataFrame, title_prefix: str = "C") -> None:
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_color(LIGHT_BORDER)
        spine.set_linewidth(0.75)
    classes = ["stable_support", "environment_confounded", "cross_root_conflict", "weak_or_ambiguous"]
    labels = [nice_class_name(x) for x in classes if (cmi["_class"] == x).any()]
    data = [cmi.loc[cmi["_class"] == x, "cmi_env_drop"].dropna().to_numpy(float) for x in classes if (cmi["_class"] == x).any()]
    colors = [class_color(x) for x in classes if (cmi["_class"] == x).any()]
    if data:
        bp = ax.boxplot(data, patch_artist=True, widths=0.62, showfliers=False)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.70)
            patch.set_edgecolor("white")
        for med in bp["medians"]:
            med.set_color("black")
            med.set_linewidth(1.0)
        ax.set_xticklabels([f"{lab}\n(n={len(vals)})" for lab, vals in zip(labels, data)], fontsize=6)
    ax.set_ylabel("environment drop", fontsize=7)
    ax.tick_params(axis="y", labelsize=6)
    ax.set_title(f"{title_prefix}  Environment-drop distribution by CMI-E label", loc="left", pad=7)
    ax.set_ylim(-0.02, 1.02)


def compute_label_summary(cmi: pd.DataFrame, existing: pd.DataFrame | None = None) -> pd.DataFrame:
    if existing is not None and not existing.empty:
        out = existing.copy()
    else:
        out = (
            cmi.groupby(["root_pos", "_class"], as_index=False)
            .agg(
                n_edges=("source", "count"),
                mean_env_drop=("cmi_env_drop", "mean"),
                mean_env_trust=("cmi_env_trust", "mean"),
                mean_env_conflict=("cmi_env_conflict", "mean"),
            )
            .rename(columns={"_class": "cmi_e_edge_label"})
        )
        out["cmi_e_edge_label"] = out["cmi_e_edge_label"].map(nice_class_name)
    return out


def plot_root_summary(ax: plt.Axes, summary: pd.DataFrame, roots_meta: pd.DataFrame, title_prefix: str = "D") -> None:
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_color(LIGHT_BORDER)
        spine.set_linewidth(0.75)

    if summary.empty:
        ax.text(0.5, 0.5, "No root-wise CMI-E summary found", ha="center", va="center", transform=ax.transAxes, color=MUTED, fontsize=8)
        ax.set_title(f"{title_prefix}  Root-wise CMI-E label summary", loc="left", pad=7)
        return

    df = summary.copy()
    if "cmi_e_edge_label" in df.columns:
        df["_class"] = df["cmi_e_edge_label"].map(lambda x: classify_cmie(x))
    else:
        df["_class"] = "weak_or_ambiguous"
    if "n_edges" not in df.columns:
        df["n_edges"] = 1
    classes = ["stable_support", "environment_confounded", "cross_root_conflict", "weak_or_ambiguous"]
    roots = sorted(pd.to_numeric(df["root_pos"], errors="coerce").dropna().astype(int).unique().tolist())
    bottoms = np.zeros(len(roots), dtype=float)

    root_labels = []
    for rp in roots:
        rid = roots_meta.loc[roots_meta["root_pos"] == rp, "root_id"].astype(str)
        rid_txt = rid.iloc[0] if len(rid) else f"R{rp}"
        root_labels.append(f"R{rp}\n{rid_txt}")

    for cls in classes:
        vals = []
        for rp in roots:
            val = df.loc[(pd.to_numeric(df["root_pos"], errors="coerce").astype("Int64") == rp) & (df["_class"] == cls), "n_edges"].sum()
            vals.append(float(val))
        vals = np.asarray(vals, dtype=float)
        totals = (
            df.groupby("root_pos")["n_edges"].sum()
            .reindex(roots)
            .fillna(0)
            .to_numpy(float)
        )
        frac = np.divide(vals, totals, out=np.zeros_like(vals), where=totals > 0)
        ax.bar(np.arange(len(roots)), frac, bottom=bottoms, color=class_color(cls), width=0.62, label=nice_class_name(cls), edgecolor="white", linewidth=0.4)
        bottoms += frac

    totals = (
        df.groupby("root_pos")["n_edges"].sum()
        .reindex(roots)
        .fillna(0)
        .to_numpy(float)
    )
    ax.set_ylim(0, 1.08)
    ax.set_xticks(np.arange(len(roots)))
    ax.set_xticklabels(root_labels, fontsize=6)
    ax.set_ylabel("fraction of candidate edges", fontsize=7)
    ax.tick_params(axis="y", labelsize=6)
    for xpos, total in enumerate(totals):
        ax.text(xpos, 1.02, f"n={int(total)}", ha="center", va="bottom", fontsize=5.8, color=MUTED)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        fontsize=6.0,
        frameon=True,
        facecolor="white",
        edgecolor=LIGHT_BORDER,
    )
    ax.set_title(f"{title_prefix}  Root-wise CMI-E label summary", loc="left", pad=7)


def select_top_edges_for_heatmap(cmi: pd.DataFrame, max_edges: int) -> pd.DataFrame:
    table = cmi.copy()
    table["priority"] = np.maximum.reduce([
        table.get("cmi_env_trust", pd.Series(0.0, index=table.index)).fillna(0).to_numpy(float),
        table.get("cmi_env_drop", pd.Series(0.0, index=table.index)).fillna(0).to_numpy(float),
        table.get("cmi_env_conflict", pd.Series(0.0, index=table.index)).fillna(0).to_numpy(float),
    ])
    table["class_rank"] = table["_class"].map(class_order)
    table = table.sort_values(["class_rank", "priority"], ascending=[False, False])
    out = table.head(int(max_edges)).copy()
    out["edge_label"] = out.apply(
        lambda r: f"R{int(r['root_pos'])}  {str(r['source_name'])}→{str(r['target_name'])}" if pd.notna(r.get("root_pos")) else f"{str(r['source_name'])}→{str(r['target_name'])}",
        axis=1,
    )
    return out


def plot_edge_heatmap(ax: plt.Axes, top_edges: pd.DataFrame, lambda_drop: float, lambda_trust: float, title_prefix: str = "E") -> None:
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_color(LIGHT_BORDER)
        spine.set_linewidth(0.75)

    if top_edges.empty:
        ax.text(0.5, 0.5, "No edge evidence available", ha="center", va="center", transform=ax.transAxes, color=MUTED, fontsize=8)
        ax.set_title(f"{title_prefix}  Edge evidence heatmap", loc="left", pad=7)
        return

    table = top_edges.copy()
    table["cmi_e_penalty_v6"] = lambda_drop * table["cmi_env_drop"].fillna(0.0) - lambda_trust * table["cmi_env_trust"].fillna(0.0)
    cols = ["cmi_raw", "cmi_env", "cmi_env_drop", "cmi_env_trust", "cmi_env_conflict", "cmi_e_penalty_v6"]
    data = table[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    normed = data.copy()
    for c in cols:
        v = data[c].to_numpy(float)
        lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
        if hi > lo:
            normed[c] = (v - lo) / (hi - lo)
        else:
            normed[c] = 0.0

    im = ax.imshow(normed.to_numpy(float), aspect="auto", interpolation="nearest", cmap=evidence_cmap(), vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(["raw", "env", "drop", "trust", "conflict", "penalty"], fontsize=6)

    n = len(table)
    if n <= 18:
        ax.set_yticks(np.arange(n))
        ax.set_yticklabels(table["edge_label"].astype(str).tolist(), fontsize=5.4)
    else:
        step = max(5, int(np.ceil(n / 6)))
        ticks = np.arange(0, n, step)
        ax.set_yticks(ticks)
        ax.set_yticklabels([str(int(t) + 1) for t in ticks], fontsize=6)
        ax.set_ylabel("ranked top edges\n(full labels in CSV)", fontsize=6.5)

    # Thin class-color side strip.
    for y, cls in enumerate(table["_class"].astype(str).tolist()):
        ax.add_patch(plt.Rectangle((-0.62, y - 0.5), 0.25, 1.0, color=class_color(cls), transform=ax.transData, clip_on=False, linewidth=0))

    ax.set_title(f"{title_prefix}  Compact edge evidence heatmap", loc="left", pad=7)
    ax.tick_params(axis="y", length=0)
    cbar = plt.colorbar(im, ax=ax, fraction=0.018, pad=0.012)
    cbar.ax.tick_params(labelsize=6)
    cbar.set_label("column-wise normalized value", fontsize=7)



def save_single_panel(fig_path_stem: Path, fig: plt.Figure, dpi: int) -> None:
    fig.savefig(fig_path_stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(fig_path_stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_overview(
    outdir: Path,
    display_name: str,
    projection: dict[str, Any] | None,
    meta_coords: np.ndarray | None,
    roots_meta: pd.DataFrame,
    cmi_overlay: pd.DataFrame,
    cmi_all: pd.DataFrame,
    summary: pd.DataFrame,
    top_edges: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    """Main v8 overview with tighter 2x2 layout and no footer note."""
    fig = plt.figure(figsize=(13.2, 8.6), facecolor="white")
    gs = GridSpec(
        2,
        2,
        figure=fig,
        left=0.055,
        right=0.985,
        top=0.87,
        bottom=0.085,
        width_ratios=[1.02, 1.00],
        height_ratios=[1.00, 0.92],
        hspace=0.30,
        wspace=0.25,
    )

    axA = fig.add_subplot(gs[0, 0])
    plot_combined_candidate_overlay(
        axA,
        projection,
        meta_coords,
        roots_meta,
        cmi_all,
        cmi_overlay,
        title="A  Original candidate graph with CMI-E-modified edges",
        show_legend=True,
        max_base_edges=int(args.base_edge_max_draw),
    )

    axB = fig.add_subplot(gs[0, 1])
    plot_raw_vs_env(
        axB,
        cmi_all,
        max_points=int(args.scatter_max_points),
        seed=int(args.random_state),
        title_prefix="B",
    )

    axC = fig.add_subplot(gs[1, 0])
    plot_drop_distribution(axC, cmi_all, title_prefix="C")

    axD = fig.add_subplot(gs[1, 1])
    plot_root_summary(axD, summary, roots_meta, title_prefix="D")

    fig.suptitle(
        f"{display_name}: CMI-E confounding-aware edge evidence",
        fontsize=14,
        weight="semibold",
        y=0.965,
    )

    save_single_panel(outdir / "cmi_e_overview_v8", fig, args.dpi)



def save_scatter(outdir: Path, display_name: str, cmi_all: pd.DataFrame, args: argparse.Namespace) -> None:
    fig = plt.figure(figsize=(6.6, 5.6), facecolor="white")
    ax = fig.add_subplot(1, 1, 1)
    plot_raw_vs_env(ax, cmi_all, max_points=int(args.scatter_max_points), seed=int(args.random_state), title_prefix="")
    ax.set_title(f"{display_name}: raw vs environment-adjusted dependency", loc="left", pad=7)
    save_single_panel(outdir / "cmi_e_raw_vs_env_scatter_v8", fig, args.dpi)


def save_summary(outdir: Path, display_name: str, summary: pd.DataFrame, roots_meta: pd.DataFrame, args: argparse.Namespace) -> None:
    fig = plt.figure(figsize=(7.0, 5.2), facecolor="white")
    ax = fig.add_subplot(1, 1, 1)
    plot_root_summary(ax, summary, roots_meta, title_prefix="")
    ax.set_title(f"{display_name}: root-wise CMI-E label summary", loc="left", pad=7)
    save_single_panel(outdir / "cmi_e_label_summary_v8", fig, args.dpi)


def save_heatmap(outdir: Path, display_name: str, top_edges: pd.DataFrame, args: argparse.Namespace) -> None:
    fig = plt.figure(figsize=(8.8, max(4.8, 0.18 * len(top_edges) + 2.5)), facecolor="white")
    ax = fig.add_subplot(1, 1, 1)
    plot_edge_heatmap(ax, top_edges, lambda_drop=float(args.lambda_drop), lambda_trust=float(args.lambda_trust), title_prefix="")
    ax.set_title(f"{display_name}: edge evidence heatmap", loc="left", pad=7)
    save_single_panel(outdir / "cmi_e_edge_heatmap_v8", fig, args.dpi)


def save_overlay_only(
    outdir: Path,
    display_name: str,
    projection: dict[str, Any] | None,
    meta_coords: np.ndarray | None,
    roots_meta: pd.DataFrame,
    cmi_overlay: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    # Combined clean overlay.
    fig = plt.figure(figsize=(6.8, 5.8), facecolor="white")
    ax = fig.add_subplot(1, 1, 1)
    plot_edge_overlay(
        ax,
        projection,
        meta_coords,
        roots_meta,
        cmi_overlay,
        title=f"{display_name}: selected CMI-E edge evidence",
        show_legend=True,
    )
    save_single_panel(outdir / "cmi_e_edge_overlay_v8", fig, args.dpi)

    # Class-specific overlays for easier inspection.
    for cls, stem, title in [
        ("stable_support", "cmi_e_stable_support_overlay_v8", "environment-stable support edges"),
        ("environment_confounded", "cmi_e_confounded_overlay_v8", "environment-confounded edges"),
        ("cross_root_conflict", "cmi_e_cross_root_conflict_overlay_v8", "cross-root environmental conflict edges"),
    ]:
        sub = cmi_overlay[cmi_overlay["_class"] == cls].copy()
        fig = plt.figure(figsize=(6.8, 5.8), facecolor="white")
        ax = fig.add_subplot(1, 1, 1)
        plot_edge_overlay(
            ax,
            projection,
            meta_coords,
            roots_meta,
            sub,
            title=f"{display_name}: {title}",
            show_legend=True,
        )
        save_single_panel(outdir / stem, fig, args.dpi)


def run_one(project_root: Path, final_root: Path, dataset: str, args: argparse.Namespace) -> Path:
    run_dir = run_dir_path(final_root, dataset)
    outdir = ensure_dir(args.out_root / dataset)
    display_name = DISPLAY_NAMES.get(dataset, dataset)

    cmi = load_cmi_table(run_dir)
    roots_meta = load_roots_meta(run_dir, cmi)

    projection, meta_coords, _ = setup_cluster_projection(project_root, final_root, dataset, args)
    if meta_coords is None:
        raise RuntimeError(
            f"Could not recover metacell UMAP coordinates for {dataset}. "
            f"Check dense root: {args.dense_root}"
        )

    label_summary_existing = read_csv_if_exists(run_dir / "cmi_e_label_summary.csv")
    summary = compute_label_summary(cmi, label_summary_existing if not label_summary_existing.empty else None)

    cmi_overlay = build_overlay_subset(cmi, args)
    top_edges = select_top_edges_for_heatmap(cmi, max_edges=int(args.heatmap_top_edges))
    top_edges.to_csv(outdir / "cmi_e_top_edges_v8.csv", index=False, encoding="utf-8-sig")

    save_overview(outdir, display_name, projection, meta_coords, roots_meta, cmi_overlay, cmi, summary, top_edges, args)
    save_scatter(outdir, display_name, cmi, args)
    save_summary(outdir, display_name, summary, roots_meta, args)
    save_heatmap(outdir, display_name, top_edges, args)
    save_overlay_only(outdir, display_name, projection, meta_coords, roots_meta, cmi_overlay, args)

    env_diag = read_csv_if_exists(run_dir / "cmi_e_environment_diagnostics.csv")
    if not env_diag.empty:
        env_diag.to_csv(outdir / "cmi_e_environment_diagnostics_copy_v3.csv", index=False, encoding="utf-8-sig")

    manifest = pd.DataFrame([
        {"file": "cmi_e_overview_v8.png", "description": "Main multi-panel CMI-E evidence figure."},
        {"file": "cmi_e_edge_overlay_v8.png", "description": "Standalone selected CMI-E edge label overlay on cluster UMAP."},
        {"file": "cmi_e_stable_support_overlay_v8.png", "description": "Stable-support-only edge overlay."},
        {"file": "cmi_e_confounded_overlay_v8.png", "description": "Environment-confounded-only edge overlay."},
        {"file": "cmi_e_cross_root_conflict_overlay_v8.png", "description": "Cross-root-conflict-only edge overlay."},
        {"file": "cmi_e_raw_vs_env_scatter_v8.png", "description": "Raw vs environment-adjusted dependency scatter."},
        {"file": "cmi_e_label_summary_v8.png", "description": "Root-wise CMI-E label summary."},
        {"file": "cmi_e_edge_heatmap_v8.png", "description": "Top-edge evidence heatmap."},
        {"file": "cmi_e_top_edges_v8.csv", "description": "Top edges used in the heatmap."},
    ])
    manifest.to_csv(outdir / "cmi_e_visualization_manifest_v8.csv", index=False, encoding="utf-8-sig")
    return outdir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize CMI-E confounding-aware edge evidence.")
    parser.add_argument("--project-root", type=Path, required=True, help="Project root, e.g. D:\\桌面\\BASE_CASCAT")
    parser.add_argument("--final-root", type=Path, default=None, help="Final tree-result root, e.g. D:\\桌面\\BASE_CASCAT\\outputs\\outputs")
    parser.add_argument("--datasets", nargs="+", default=["all"], help="Dataset names or 'all'.")
    parser.add_argument("--out-root", type=Path, default=Path("outputs/CB_figure/cmi_e_v8"))
    parser.add_argument("--dense-root", default="data/raw_cell_dense_embedding_bundle", help="Dense raw-cell UMAP bundle root.")
    parser.add_argument("--cluster-n-clusters", default="auto", help="Use auto to match the auto-k cluster figure or pass an integer.")
    parser.add_argument("--cluster-min-clusters", type=int, default=14)
    parser.add_argument("--cluster-max-clusters", type=int, default=35)
    parser.add_argument("--random-state", type=int, default=20260706)
    parser.add_argument("--dpi", type=int, default=300)

    parser.add_argument("--overlay-stable-per-root", type=int, default=12, help="Top stable-support edges per root in overlays.")
    parser.add_argument("--overlay-confounded-per-root", type=int, default=8, help="Top environment-confounded edges per root in overlays.")
    parser.add_argument("--overlay-conflict-per-root", type=int, default=8, help="Top cross-root conflict edges per root in overlays.")
    parser.add_argument("--show-neutral", action="store_true", help="Also draw a small number of weak/ambiguous edges on the overlay.")
    parser.add_argument("--overlay-neutral-edges", type=int, default=20)
    parser.add_argument("--scatter-max-points", type=int, default=2200)
    parser.add_argument("--heatmap-top-edges", type=int, default=28)
    parser.add_argument("--base-edge-max-draw", type=int, default=900, help="Maximum de-duplicated original candidate edges to draw in panel A.")
    parser.add_argument("--lambda-drop", type=float, default=0.08, help="Default v6 lambda_drop for derived penalty display.")
    parser.add_argument("--lambda-trust", type=float, default=0.02, help="Default v6 lambda_trust for derived penalty display.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    final_root = args.final_root.resolve() if args.final_root is not None else final_root_dir(project_root)
    args.out_root = (project_root / args.out_root) if not args.out_root.is_absolute() else args.out_root
    ensure_dir(args.out_root)

    datasets = parse_dataset_arg(args.datasets)
    print("[RUN] CMI-E visualization v8", flush=True)
    print(f"[RUN] project_root={project_root}", flush=True)
    print(f"[RUN] final_root={final_root}", flush=True)
    print(f"[RUN] datasets={', '.join(datasets)}", flush=True)

    failures: list[tuple[str, str, str]] = []
    out_rows: list[dict[str, str]] = []
    for dataset in datasets:
        try:
            outdir = run_one(project_root, final_root, dataset, args)
            print(f"[DONE] {dataset}: {outdir}", flush=True)
            out_rows.append({"dataset": dataset, "status": "ok", "output_dir": str(outdir)})
        except Exception as exc:
            traceback.print_exc()
            failures.append((dataset, type(exc).__name__, str(exc)))
            out_rows.append({"dataset": dataset, "status": "failed", "output_dir": "", "message": str(exc)})

    pd.DataFrame(out_rows).to_csv(args.out_root / "run_manifest_cmi_e_v8.csv", index=False, encoding="utf-8-sig")

    if failures:
        print("\n[FAILURES]", flush=True)
        for item in failures:
            print(item, flush=True)
        return 1

    print("\n[DONE] all requested datasets completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
