#!/usr/bin/env python3
"""Evidence-labelled crops of the frozen xenium_breast representative paths.

Badges mark nodes with a local marker-expression maximum within an early,
middle, or late *displayed-path* pseudotime segment. They are descriptive
readouts, not new trajectory inference or proof of cell-state conversion.
"""

from __future__ import annotations

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import networkx as nx
import numpy as np
import pandas as pd

import preview_angular_all_roots_dualspace_breast as base


EXPRESSION = (base.PROJECT / "outputs" / "reports_v7_8_1_FROZEN"
              / "trajectory_evidence_v781_frozen_A0" / "node_expression_cache"
              / "xenium_breast_node_expression.npz")
BIOLOGY = {
    "C13": {
        "title": "Luminal epithelial-state path",
        "context": "Formal component: tumor epithelial nodes",
        "stages": [
            ("Luminal epithelial", "FOXA1 / GATA3", ("FOXA1", "GATA3")),
            ("Proliferation-enriched", "MKI67 / TOP2A", ("MKI67", "TOP2A")),
            ("CLDN4/CEACAM6-rich", "Epithelial-associated", ("CLDN4", "CEACAM6")),
        ],
    },
    "C00": {
        "title": "T-cell-associated regions",
        "context": "Formal component: lymphoid nodes",
        "stages": [
            ("IL7R-high T-like", "IL7R / CCR7", ("IL7R", "CCR7")),
            ("Effector-associated", "CCL5 / GZMA", ("CCL5", "GZMA")),
            ("Cytotoxic-associated", "CD8A / NKG7", ("CD8A", "NKG7")),
        ],
    },
    "C21": {
        "title": "T-cell-associated regions",
        "context": "Formal component: lymphoid nodes",
        "stages": [
            ("IL7R-high T-like", "IL7R / CCR7", ("IL7R", "CCR7")),
            ("Effector-associated", "CCL5 / GZMA", ("CCL5", "GZMA")),
            ("Cytotoxic-associated", "CD8A / NKG7", ("CD8A", "NKG7")),
        ],
    },
}


def select_badges(root, path, root_pt, expression, gene_index, positions):
    nodes = np.array(sorted(path["graph"].nodes), dtype=int)
    pt = root_pt.set_index("node_id").loc[nodes, "pt_display"].to_numpy(float)
    # Segment ranks are specific to the plotted subset; do not relabel the
    # component-wide phase definitions used in the frozen biological report.
    ranks = pd.Series(pt).rank(method="average", pct=True).to_numpy()
    windows = [(0, 0.34), (0.34, 0.68), (0.68, 1.01)]
    xy = positions.loc[nodes, ["umap_1", "umap_2"]].to_numpy(float)
    out = []
    for i, (label, markers, genes) in enumerate(BIOLOGY[root]["stages"]):
        a, b = windows[i]
        candidates = np.where((ranks >= a) & (ranks < b))[0]
        if not len(candidates):
            raise ValueError(f"{root}: no nodes in badge segment {i}")
        values = expression[nodes][:, [gene_index[g] for g in genes]]
        # Normalize marker abundance over this displayed path only. Requiring
        # both genes makes a single outlier less likely to drive a badge.
        q10, q90 = np.quantile(values, [0.10, 0.90], axis=0)
        scaled = np.clip((values - q10) / np.maximum(q90 - q10, 1e-6), 0, 1)
        score = np.min(scaled, axis=1)
        # A small graph-neighbourhood average protects against isolated peaks.
        local = np.zeros(len(nodes), dtype=float)
        index = {node: j for j, node in enumerate(nodes)}
        for j, node in enumerate(nodes):
            nearby = nx.single_source_shortest_path_length(path["graph"], int(node), cutoff=2)
            local[j] = np.mean([score[index[k]] for k in nearby])
        ranked = candidates[np.argsort(local[candidates])[::-1]]
        chosen = int(ranked[0])
        for idx in ranked:
            if all(np.linalg.norm(xy[idx] - xy[other["xy_index"]]) > 0.48
                   for other in out):
                chosen = int(idx)
                break
        out.append({
            "badge": i + 1, "root": root, "node_id": int(nodes[chosen]),
            "xy_index": chosen, "umap_1": float(xy[chosen, 0]),
            "umap_2": float(xy[chosen, 1]), "path_pt_rank": float(ranks[chosen]),
            "label": label, "marker_pair": markers,
            "gene_1": genes[0], "gene_1_expression": float(values[chosen, 0]),
            "gene_2": genes[1], "gene_2_expression": float(values[chosen, 1]),
            "local_marker_score": float(local[chosen]),
            "evidence": "node expression cache; 2-hop local marker maximum in path-time segment",
        })
    return out


def draw_one(root, path, cells, positions, badges):
    color = base.LINE[root]
    points = base.cell_rgba(cells)
    fig = plt.figure(figsize=(12.6, 6.5), facecolor="white")
    ax = fig.add_axes([0.025, 0.15, 0.675, 0.77])
    info = fig.add_axes([0.73, 0.15, 0.245, 0.77])
    info.axis("off")
    ax.scatter(cells.umap_1, cells.umap_2, s=1.85, c=points,
               linewidths=0, rasterized=True, zorder=1)
    base.draw_edges(ax, {root: path}, positions, "umap_1", "umap_2",
                    roots_to_draw=[root], arrow_limit=11, umap_spacing=0.027)
    node_xy = positions.loc[list(path["graph"].nodes),
                            ["umap_1", "umap_2"]].to_numpy(float)
    lo, hi = node_xy.min(axis=0), node_xy.max(axis=0)
    pad = np.maximum(0.44, 0.12 * (hi - lo))
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Numbered badges point to measured path nodes. Long text stays in a
    # dedicated column so the branch geometry and pseudotime remain visible.
    for row in badges:
        ax.scatter(row["umap_1"], row["umap_2"], s=430, c="white",
                   edgecolors=color, linewidths=2.2, zorder=12)
        ax.text(row["umap_1"], row["umap_2"], str(row["badge"]),
                ha="center", va="center", fontsize=10.5, fontweight="bold",
                color=color, zorder=13)

    info.text(0, 0.99, "MARKER-ASSOCIATED REGIONS", fontsize=10.5, fontweight="bold",
              color="#344054", va="top")
    info.text(0, 0.93, BIOLOGY[root]["context"], fontsize=9, color="#667085",
              va="top")
    for i, row in enumerate(badges):
        y = 0.80 - 0.225 * i
        info.scatter([0.035], [y], s=360, c="white", edgecolors=color,
                     linewidths=2, transform=info.transAxes, zorder=2)
        info.text(0.035, y, str(row["badge"]), transform=info.transAxes,
                  ha="center", va="center", color=color, fontweight="bold", fontsize=10)
        info.text(0.11, y + 0.02, row["label"], transform=info.transAxes,
                  ha="left", va="center", fontsize=11, fontweight="bold", color="#17212e")
        info.text(0.11, y - 0.055, row["marker_pair"], transform=info.transAxes,
                  ha="left", va="center", fontsize=9.5, color="#596579")
    info.text(0, 0.065,
              "Numbered nodes are local marker readouts.\n"
              "Branches do not imply a single 1-2-3 lineage.",
              transform=info.transAxes, fontsize=8.8, color="#667085",
              va="bottom", linespacing=1.35)
    info.set_xlim(0, 1)
    info.set_ylim(0, 1)

    fig.text(0.025, 0.965,
             f"xenium_breast  |  {base.ROOT_LABELS[root]}  |  {BIOLOGY[root]['title']}",
             fontsize=15, fontweight="bold", ha="left", va="top")
    grad = np.linspace(0, 1, 256)
    a = np.array(to_rgba(base.STOPS[root][0])[:3])
    b = np.array(to_rgba(base.STOPS[root][1])[:3])
    grad_ax = fig.add_axes([0.11, 0.075, 0.45, 0.019])
    grad_ax.imshow((a[None, :] * (1 - grad[:, None]) + b[None, :] * grad[:, None])[None, :, :],
                   aspect="auto", extent=(0, 1, 0, 1))
    grad_ax.set_xticks([0, 1], ["early", "late"], fontsize=8)
    grad_ax.set_yticks([])
    grad_ax.tick_params(axis="x", length=0)
    for spine in grad_ax.spines.values():
        spine.set_visible(False)
    fig.text(0.025, 0.105, "Pseudotime", fontsize=9, color=color, fontweight="bold")
    fig.text(0.025, 0.025,
             "Grey = other cells  ·  star = exact anchor  ·  arrow = formally inferred edge direction",
             fontsize=8, color="#596579")
    stem = base.OUTPUT / f"xenium_breast_{root}_umap_angular_zoom_biological"
    fig.savefig(stem.with_suffix(".png"), dpi=240)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    plt.close(fig)


def main():
    mpl.use("Agg")
    mpl.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    base.OUTPUT.mkdir(parents=True, exist_ok=True)
    paths, _, all_pt = base.load_formal_paths()
    raw = base.load_cells()
    positions = raw.groupby("node_id").agg(
        spatial_1=("spatial_1", "mean"), spatial_2=("spatial_2", "mean"))
    umap = pd.read_csv(base.EMBED / f"{base.DATASET}_metacells_selected_umap.csv")
    positions = positions.join(umap.set_index("node_id")[["umap_1", "umap_2"]],
                               validate="one_to_one")
    cache = np.load(EXPRESSION, allow_pickle=True)
    expression = cache["expression"]
    genes = cache["genes"].astype(str)
    gene_index = {g: i for i, g in enumerate(genes)}
    if expression.shape[0] != len(positions) or not np.array_equal(
        positions.index.to_numpy(), np.arange(len(positions))
    ):
        raise ValueError("Expression cache cannot be indexed by formal node_id")
    audit = []
    for root, path in paths.items():
        root_pt = all_pt.loc[all_pt.root.eq(root), ["node_id", "pt_display"]]
        cells = raw.merge(root_pt, on="node_id", how="left", validate="many_to_one")
        cells["root"] = np.where(cells.pt_display.notna(), root, None)
        badges = select_badges(root, path, root_pt, expression, gene_index, positions)
        draw_one(root, path, cells, positions, badges)
        for row in badges:
            audit.append({k: v for k, v in row.items() if k != "xy_index"})
    pd.DataFrame(audit).to_csv(base.OUTPUT / "biological_badge_evidence.csv", index=False)
    (base.OUTPUT / "biological_badge_note.json").write_text(json.dumps({
        "scope": "three frozen representative paths only",
        "expression_source": str(EXPRESSION.relative_to(base.PROJECT)),
        "labels": "descriptive marker-associated cell states, not causal transitions",
        "selection": "two-gene local maxima within early/middle/late displayed-path rank thirds",
        "direction": "arrows only on exact_anchor_outward formal edges",
        "background": "root-specific formal component pseudotime; unrelated cells grey",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(audit)[["root", "badge", "node_id", "label", "marker_pair",
                                "gene_1_expression", "gene_2_expression"]].to_string(index=False))


if __name__ == "__main__":
    main()
