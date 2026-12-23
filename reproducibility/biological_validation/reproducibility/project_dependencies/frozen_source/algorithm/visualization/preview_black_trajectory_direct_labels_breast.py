#!/usr/bin/env python3
"""One-panel UMAP views: marker-defined cell states and black formal paths."""

from __future__ import annotations

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

import preview_angular_all_roots_dualspace_breast as base
import preview_stream_paga_biology_breast as bio


OUT = base.OUTPUT / "black_trajectory_direct_labels"
INK = "#111820"
LABELS = {
    "C13": ["Luminal epithelial", "Cycling epithelial", "CLDN4/CEACAM6-rich"],
    "C00": ["IL7R/CCR7-rich T-like", "CCL5/GZMA-rich", "CD8/NKG7-rich"],
    "C21": ["IL7R/CCR7-rich T-like", "CCL5/GZMA-rich", "CD8/NKG7-rich"],
}
LABEL_TEXT_POSITIONS = {
    "C00": {0: (3.10, 14.87), 1: (4.13, 15.68), 2: (4.73, 15.14)},
    "C21": {0: (2.99, 14.89), 1: (4.79, 15.53), 2: (4.17, 9.31)},
}
STAGE_TEXT = {
    "C13": [
        ("1  ROOT-PROXIMAL", "Luminal epithelial identity"),
        ("2  INTERMEDIATE", "Cell-cycle program peaks"),
        ("3  DISTAL", "Basal-like markers rise"),
    ],
    "C00": [
        ("1  ROOT-PROXIMAL", "Memory-associated T program"),
        ("2  INTERMEDIATE", "Memory down / cytotoxic up"),
        ("3  DISTAL", "Cytotoxic-associated program"),
    ],
    "C21": [
        ("1  ROOT-PROXIMAL", "Memory-associated T program"),
        ("2  INTERMEDIATE", "Memory down / cytotoxic up"),
        ("3  DISTAL", "Cytotoxic-associated program"),
    ],
}


def assert_stage_evidence(root, trend_table):
    part = trend_table.loc[(trend_table.dataset == base.DATASET)
                           & (trend_table.root_cluster == root)].set_index("program_code")
    if root == "C13":
        cycle = part.loc["cell_cycle"]
        basal = part.loc["basal_epithelial"]
        assert cycle.intermediate_score > cycle.anchor_proximal_score
        assert cycle.intermediate_score > cycle.distal_score
        assert basal.distal_score > basal.anchor_proximal_score
    else:
        memory = part.loc["t_memory"]
        cytotoxic = part.loc["t_cytotoxic"]
        assert memory.anchor_proximal_score > memory.intermediate_score > memory.distal_score
        assert cytotoxic.anchor_proximal_score < cytotoxic.intermediate_score < cytotoxic.distal_score


def draw_stage_strip(fig, root):
    left, right = .055, .945
    gap = .023
    width = (right-left-2*gap)/3
    y = .795
    fig.text(left, .850,
             "PROGRAM TREND ALONG ROOT-ORIENTED PSEUDOTIME  ·  not left-to-right UMAP position",
             fontsize=7.0, fontweight="bold", color="#66727d", va="top")
    for i, (heading, state) in enumerate(STAGE_TEXT[root]):
        x = left + i*(width+gap)
        fig.text(x, y, heading, fontsize=7.2, fontweight="bold", color="#66727d",
                 va="top", bbox=dict(boxstyle="round,pad=.35", facecolor="#f2f4f6",
                                     edgecolor="none"))
        fig.text(x, y-.040, state, fontsize=8.1, fontweight="semibold",
                 color=INK, va="top")
        if i < 2:
            fig.add_artist(FancyArrowPatch((x+width-.018, y-.045),
                                           (x+width+gap-.010, y-.045),
                                           transform=fig.transFigure, arrowstyle="-|>",
                                           mutation_scale=11, lw=1.25,
                                           facecolor=INK, edgecolor=INK))


def bounds_for(path, positions):
    xy = positions.loc[list(path["graph"].nodes), ["umap_1", "umap_2"]].to_numpy(float)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    pad = np.maximum(.55, .15 * (hi - lo))
    return ((lo[0] - pad[0], hi[0] + pad[0]),
            (lo[1] - pad[1], hi[1] + pad[1]))


def label_positions(cells, bounds):
    """Find separated, locally enriched positions for each marker program."""
    xy = cells[["umap_1", "umap_2"]].to_numpy(float)
    klass = cells.program_class.to_numpy(float)
    x_edges = np.linspace(*bounds[0], 43)
    y_edges = np.linspace(*bounds[1], 43)
    all_h = gaussian_filter(np.histogram2d(xy[:, 0], xy[:, 1],
                                           bins=(x_edges, y_edges))[0], 1.0)
    x_centres = (x_edges[:-1] + x_edges[1:]) / 2
    y_centres = (y_edges[:-1] + y_edges[1:]) / 2
    candidates = {}
    for k in range(3):
        sub = xy[klass == k]
        if len(sub) == 0:
            continue
        own = gaussian_filter(np.histogram2d(sub[:, 0], sub[:, 1],
                                             bins=(x_edges, y_edges))[0], 1.0)
        score = own / np.sqrt(all_h + 1)
        score[own < np.max(own) * .12] = 0
        indices = np.argsort(score.ravel())[::-1][:100]
        candidates[k] = [(float(score.ravel()[i]),
                          np.array([x_centres[np.unravel_index(i, score.shape)[0]],
                                    y_centres[np.unravel_index(i, score.shape)[1]]]))
                         for i in indices]
    diagonal = float(np.linalg.norm([np.diff(bounds[0])[0], np.diff(bounds[1])[0]]))
    selected = {}
    for k in sorted(candidates, key=lambda c: candidates[c][0][0], reverse=True):
        for _, pos in candidates[k]:
            if all(np.linalg.norm(pos - prior) > .13 * diagonal
                   for prior in selected.values()):
                selected[k] = pos
                break
        if k not in selected:
            selected[k] = candidates[k][0][1]
    return selected


def draw_black_graph(ax, path, positions):
    cue_candidates = []
    for u, v in path["graph"].edges:
        row = path["lookup"][base.key(u, v)]
        if row.direction_status == "exact_anchor_outward":
            a = positions.loc[int(row.oriented_source), ["umap_1", "umap_2"]].to_numpy(float)
            b = positions.loc[int(row.oriented_target), ["umap_1", "umap_2"]].to_numpy(float)
            ax.add_patch(FancyArrowPatch(tuple(a), tuple(b), arrowstyle="-|>",
                                         mutation_scale=8.0, linewidth=1.75,
                                         facecolor=INK, edgecolor=INK,
                                         shrinkA=0, shrinkB=0, zorder=7))
            cue_candidates.append((float(np.linalg.norm(b-a)), a, b))
        else:
            p = positions.loc[[u, v], ["umap_1", "umap_2"]].to_numpy(float)
            ax.plot(p[:, 0], p[:, 1], color=INK, lw=1.55, alpha=.82,
                    solid_capstyle="round", zorder=6)
    extent = np.ptp(positions[["umap_1", "umap_2"]].to_numpy(float), axis=0)
    diagonal = float(np.linalg.norm(extent))
    shown = []
    for length, a, b in sorted(cue_candidates, key=lambda row: row[0], reverse=True):
        if length < .012 * diagonal:
            continue
        midpoint = (a+b)/2
        if any(np.linalg.norm(midpoint - m) < .047 * diagonal for m in shown):
            continue
        ax.add_patch(FancyArrowPatch(tuple(a+.26*(b-a)), tuple(a+.72*(b-a)),
                                     arrowstyle="-|>", mutation_scale=15.0,
                                     linewidth=2.1, facecolor=INK, edgecolor=INK,
                                     shrinkA=0, shrinkB=0, zorder=9))
        shown.append(midpoint)
        if len(shown) >= 7:
            break
    hub = path["hub"]
    x, y = positions.loc[hub, ["umap_1", "umap_2"]]
    ax.scatter([x], [y], s=110, marker="*", c=INK, edgecolors="white",
               linewidths=.85, zorder=13)
    for terminal in path["terminals"]:
        x, y = positions.loc[terminal, ["umap_1", "umap_2"]]
        ax.scatter([x], [y], s=48, facecolors="white", edgecolors=INK,
                   linewidths=1.35, zorder=14)


def draw_one(root, path, raw, root_pt, calls, positions):
    cells = raw.merge(calls[["node_id", "program_class"]], on="node_id",
                      how="left", validate="many_to_one")
    bounds = bounds_for(path, positions)
    fig = plt.figure(figsize=(8.2, 6.1), facecolor="white")
    ax = fig.add_axes([.055, .105, .89, .625])
    ax.scatter(cells.umap_1, cells.umap_2, s=1.35, c="#cbd2d8",
               alpha=.13, linewidths=0, rasterized=True, zorder=1)
    for k in [3, 0, 1, 2]:
        sub = cells.loc[cells.program_class.eq(k)]
        if sub.empty:
            continue
        color = bio.MIXED if k == 3 else bio.PROGRAMS[root][k][3]
        ax.scatter(sub.umap_1, sub.umap_2, s=2.15, c=color,
                   alpha=.28 if k == 3 else .73, linewidths=0,
                   rasterized=True, zorder=2 if k == 3 else 3)
    draw_black_graph(ax, path, positions)
    locations = label_positions(cells[cells.program_class.isin([0,1,2])], bounds)
    records = []
    for k, pos in sorted(locations.items()):
        label = LABELS[root][k]
        text_pos = LABEL_TEXT_POSITIONS.get(root, {}).get(k, tuple(pos))
        ax.annotate(label, xy=pos, xytext=text_pos,
                    ha="center", va="center", color="black",
                    fontsize=8.6 if root != "C13" else 9.0,
                    fontweight="semibold", zorder=20,
                    bbox=dict(boxstyle="round,pad=.22", facecolor="white",
                              edgecolor="none", alpha=.90),
                    arrowprops=(dict(arrowstyle="-", color="#52606c",
                                     lw=.75, shrinkA=4, shrinkB=3)
                                if root in LABEL_TEXT_POSITIONS else None))
        records.append({"root": root, "class": k, "label": label,
                        "umap_1": float(pos[0]), "umap_2": float(pos[1]),
                        "text_umap_1": float(text_pos[0]),
                        "text_umap_2": float(text_pos[1]),
                        "n_cells": int(cells.program_class.eq(k).sum())})
    ax.set_xlim(*bounds[0]); ax.set_ylim(*bounds[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_visible(False)
    fig.text(.055, .965, f"xenium_breast  |  {base.ROOT_LABELS[root]}",
             va="top", fontsize=15, fontweight="bold", color=INK)
    fig.text(.055, .904, bio.PROCESS[root], va="top", fontsize=10.2,
             color="#354350")
    draw_stage_strip(fig, root)
    fig.text(.055, .043,
             "Background: exploratory marker-defined states. Black: frozen formal paths; "
             "arrows only where direction is inferred. Computational state order, not proven differentiation.",
             fontsize=6.9, color="#596671")
    stem = OUT / f"xenium_breast_{root}_black_trajectory_labeled_states"
    fig.savefig(stem.with_suffix(".png"), dpi=260)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    plt.close(fig)
    return records


def main():
    mpl.use("Agg")
    mpl.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    OUT.mkdir(parents=True, exist_ok=True)
    paths, _, all_pt = base.load_formal_paths()
    raw = base.load_cells()
    positions = raw.groupby("node_id").agg(
        spatial_1=("spatial_1", "mean"), spatial_2=("spatial_2", "mean"))
    umap = pd.read_csv(base.EMBED / f"{base.DATASET}_metacells_selected_umap.csv")
    positions = positions.join(umap.set_index("node_id")[["umap_1", "umap_2"]],
                               validate="one_to_one")
    cache = np.load(bio.EXPR, allow_pickle=True)
    expression = cache["expression"]
    gene_index = {g: i for i, g in enumerate(cache["genes"].astype(str))}
    assert expression.shape[0] == len(positions)
    trend_table = pd.read_csv(base.PROJECT / "outputs" / "reports_v7_8_1_FROZEN"
                              / "trajectory_evidence_v781_frozen_A0"
                              / "TRAJECTORY_PROGRAM_TRENDS.csv")
    all_records = []
    for root, path in paths.items():
        assert_stage_evidence(root, trend_table)
        root_pt = all_pt.loc[all_pt.root.eq(root)]
        calls = bio.call_programs(root, root_pt.node_id, expression, gene_index)
        all_records.extend(draw_one(root, path, raw, root_pt, calls, positions))
        print(root, calls.program_class.value_counts().sort_index().to_dict())
    pd.DataFrame(all_records).to_csv(OUT / "label_positions_and_counts.csv", index=False)
    (OUT / "figure_methods.json").write_text(json.dumps({
        "layout": "one UMAP panel per root",
        "background": "same exploratory marker-program classification as previous AB figure",
        "topology": "same frozen representative formal paths, rendered black",
        "direction": "arrowhead on every exact_anchor_outward edge; un-inferred edges black with no arrow",
        "stage_strip": "root-proximal/intermediate/distal program trends from frozen trajectory evidence; assertions checked at render time",
        "risk": "marker-defined state labels are not validated cell types or proof of fate conversion"
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
