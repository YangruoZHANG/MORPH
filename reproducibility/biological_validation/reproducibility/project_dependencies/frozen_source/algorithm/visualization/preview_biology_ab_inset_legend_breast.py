#!/usr/bin/env python3
"""Two-panel breast trajectory preview with a small legend in panel A."""

from __future__ import annotations

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd

import preview_angular_all_roots_dualspace_breast as base
import preview_stream_paga_biology_breast as bio


OUT = base.OUTPUT / "biology_ab_inset_legend"


def draw_panel_b(ax, root, path, cells, positions, bounds):
    ax.scatter(cells.umap_1, cells.umap_2, s=1.75,
               c=base.cell_rgba(cells), linewidths=0, rasterized=True, zorder=1)
    # Every edge with an inferred orientation gets a filled, root-color arrow.
    # Boundary edges explicitly lacking an inferred orientation retain the
    # root's trajectory color but have no arrowhead.
    cue_candidates = []
    for u, v in path["graph"].edges:
        formal = path["lookup"][base.key(u, v)]
        if formal.direction_status == "exact_anchor_outward":
            source, target = int(formal.oriented_source), int(formal.oriented_target)
            a = positions.loc[source, ["umap_1", "umap_2"]].to_numpy(float)
            b = positions.loc[target, ["umap_1", "umap_2"]].to_numpy(float)
            ax.add_patch(FancyArrowPatch(
                tuple(a), tuple(b), arrowstyle="-|>", mutation_scale=8.5,
                linewidth=1.7, facecolor=base.LINE[root],
                edgecolor=base.LINE[root], shrinkA=0, shrinkB=0, zorder=7,
            ))
            cue_candidates.append((float(np.linalg.norm(b - a)), a, b))
        else:
            p = positions.loc[[u, v], ["umap_1", "umap_2"]].to_numpy(float)
            ax.plot(p[:, 0], p[:, 1], color=base.LINE[root], lw=1.45,
                    alpha=.65, solid_capstyle="round", zorder=5)
    # A few larger, still solid arrowheads make direction legible at page scale.
    # These only reinforce already directed edges; they never orient plain lines.
    extent = np.ptp(positions[["umap_1", "umap_2"]].to_numpy(float), axis=0)
    diagonal = float(np.linalg.norm(extent))
    shown = []
    for length, a, b in sorted(cue_candidates, key=lambda row: row[0], reverse=True):
        if length < .012 * diagonal:
            continue
        middle = (a + b) / 2
        if any(np.linalg.norm(middle - other) < .035 * diagonal for other in shown):
            continue
        p0 = a + .28 * (b - a)
        p1 = a + .72 * (b - a)
        ax.add_patch(FancyArrowPatch(
            tuple(p0), tuple(p1), arrowstyle="-|>", mutation_scale=17,
            linewidth=2.2, facecolor=base.LINE[root],
            edgecolor=base.LINE[root], shrinkA=0, shrinkB=0, zorder=9,
        ))
        shown.append(middle)
        if len(shown) >= 9:
            break
    hub = path["hub"]
    x, y = positions.loc[hub, ["umap_1", "umap_2"]]
    ax.scatter(x, y, s=95, marker="*", c=base.LINE[root],
               edgecolors="white", linewidths=.95, zorder=10)
    # Endpoints remain visible but are no longer numbered: there is no panel C
    # to which route numbers would refer.
    for terminal in path["terminals"]:
        x, y = positions.loc[terminal, ["umap_1", "umap_2"]]
        ax.scatter([x], [y], s=43, facecolors="white",
                   edgecolors=base.LINE[root], linewidths=1.35, zorder=12)
    ax.set_xlim(*bounds[0])
    ax.set_ylim(*bounds[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_one(root, path, raw, root_pt, node_calls, positions, shared, jaccard):
    cells = raw.merge(root_pt[["node_id", "pt_display"]], on="node_id",
                      how="left", validate="many_to_one")
    cells["root"] = np.where(cells.pt_display.notna(), root, None)
    cells = cells.merge(node_calls[["node_id", "program_class"]],
                        on="node_id", how="left", validate="many_to_one")
    node_xy = positions.loc[list(path["graph"].nodes),
                            ["umap_1", "umap_2"]].to_numpy(float)
    lo, hi = node_xy.min(axis=0), node_xy.max(axis=0)
    pad = np.maximum(.55, .15 * (hi - lo))
    bounds = ((lo[0] - pad[0], hi[0] + pad[0]),
              (lo[1] - pad[1], hi[1] + pad[1]))

    fig = plt.figure(figsize=(13.0, 6.7), facecolor="white")
    ax_a = fig.add_axes([.035, .15, .44, .63])
    ax_b = fig.add_axes([.525, .15, .44, .63])
    bio.draw_biology(ax_a, root, cells, bounds)
    draw_panel_b(ax_b, root, path, cells, positions, bounds)

    # Compact, one-line identity legend at the upper-right of panel A.
    handles = [Line2D([0], [0], marker="o", linestyle="none", markersize=6,
                      markerfacecolor=p[3], markeredgecolor="none", label=p[0])
               for p in bio.PROGRAMS[root]]
    handles.append(Line2D([0], [0], marker="o", linestyle="none", markersize=6,
                          markerfacecolor=bio.MIXED, markeredgecolor="none",
                          label="Mixed / unresolved"))
    # Anchor in figure coordinates: equal-aspect axes can shrink inside their
    # panel slot, otherwise the legend lands on the R2 cell cloud.
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.475, .78),
                bbox_transform=fig.transFigure,
                title="Cell program", fontsize=7.7, title_fontsize=8.0,
                frameon=True, facecolor="white", edgecolor="#d1d6dd",
                framealpha=.96, borderpad=.50, labelspacing=.39,
                handletextpad=.42, borderaxespad=.10)

    fig.text(.035, .964, f"xenium_breast  |  {base.ROOT_LABELS[root]}",
             fontsize=15, fontweight="bold", va="top")
    fig.text(.035, .910, bio.PROCESS[root], fontsize=12.2,
             fontweight="bold", color=base.LINE[root], va="top")
    if root == "C13":
        evidence = ("FOXA1/GATA3 luminal identity; MKI67/TOP2A cycling; "
                    "CLDN4/CEACAM6-rich epithelial state.")
    else:
        evidence = (f"R1/R2 share {shared} formal nodes (Jaccard {jaccard:.2f}); "
                    "these are root-conditioned views, not independent proven lineages.")
    fig.text(.035, .865, evidence, fontsize=8.7, color="#526070")
    fig.text(.035, .817, "a  Marker-program background", fontsize=11,
             fontweight="bold")
    fig.text(.525, .817, "b  Formal graph + root pseudotime", fontsize=11,
             fontweight="bold")

    ramp = fig.add_axes([.64, .095, .25, .019])
    t = np.linspace(0, 1, 256)
    early = np.array(to_rgba(base.STOPS[root][0])[:3])
    late = np.array(to_rgba(base.STOPS[root][1])[:3])
    ramp.imshow((early[None, :] * (1 - t[:, None])
                 + late[None, :] * t[:, None])[None, :, :],
                aspect="auto", extent=(0, 1, 0, 1))
    ramp.set_xticks([0, 1], ["early", "late"], fontsize=8)
    ramp.set_yticks([])
    ramp.tick_params(length=0)
    for spine in ramp.spines.values():
        spine.set_visible(False)
    fig.text(.525, .100, "Pseudotime", fontsize=8.5,
             color=base.LINE[root], fontweight="bold")
    fig.text(.035, .035,
             "A: full component; color = exploratory marker-program call. "
             "B: four selected formal routes; star = exact anchor, open circles = tips. "
             "Solid arrows = inferred directions; same-color lines without arrows = direction not inferred.",
             fontsize=8, color="#536070")
    stem = OUT / f"xenium_breast_{root}_biology_AB"
    fig.savefig(stem.with_suffix(".png"), dpi=240)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    plt.close(fig)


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
    gene_index = {gene: i for i, gene in enumerate(cache["genes"].astype(str))}
    assert expression.shape[0] == len(positions)
    shared_nodes = set(all_pt.loc[all_pt.root.eq("C00"), "node_id"]) & set(
        all_pt.loc[all_pt.root.eq("C21"), "node_id"])
    union_nodes = set(all_pt.loc[all_pt.root.isin(["C00", "C21"]), "node_id"])
    calls = []
    for root, path in paths.items():
        root_pt = all_pt.loc[all_pt.root.eq(root)]
        node_calls = bio.call_programs(root, root_pt.node_id, expression, gene_index)
        node_calls["root"] = root
        calls.append(node_calls)
        draw_one(root, path, raw, root_pt, node_calls, positions,
                 len(shared_nodes), len(shared_nodes) / len(union_nodes))
        print(root, node_calls.program_class.value_counts().sort_index().to_dict())
    pd.concat(calls).to_csv(OUT / "node_marker_program_calls.csv", index=False)
    (OUT / "figure_methods.json").write_text(json.dumps({
        "layout": "two panels only, A marker-program cells and inset categorical legend, B formal graph and pseudotime",
        "program_call": "same within-root median/IQR-scaled three-gene scores as the previous preview; unresolved remains grey",
        "topology": "unchanged frozen representative paths; solid arrows on every exact_anchor_outward edge; undirected boundary edges retain the root color without arrows",
        "risk": "candidate marker states and low-dimensional display do not prove cell conversion or fate",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
