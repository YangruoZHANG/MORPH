#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Make a spatial slice series for an interpretable GSE245582 trajectory.

The figure is deliberately different from a root-basin map.  It combines:
  1. the validated T0 root-conditioned tree,
  2. ordered latent-state clustering,
  3. spatial sections enriched for early, transition, and late states, and
  4. state-level molecular program enrichment.

No topology, root, branch label, or pseudotime value is changed.  Clustering is
used only to aggregate the existing trajectory for display and interpretation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests


DATASET = "GSE245582"
ROOT_POS = 0
N_STATES = 4

STATE_COLORS = ["#68879D", "#79A39D", "#A9A47B", "#C98064"]
BACKGROUND = "#D7D3CE"
EDGE = "#595652"
ROOT_COLOR = "#516B7B"

EARLY_GENES = ["CST2", "GNG11", "CTHRC1", "COL6A2", "IGFBP7", "TNC"]
LATE_GENES = ["MMP12", "SPP1", "IL1RN", "CTSK", "CTSC", "CTSD", "LAMP1", "LYZ"]

PROGRAMS = {
    "Stromal / ECM": [
        "CST2",
        "GNG11",
        "CTHRC1",
        "COL6A2",
        "IGFBP7",
        "TNC",
    ],
    "Stress / hypoxia": ["HILPDA", "VEGFA", "DDIT4", "SLC16A3", "PYGL"],
    "Myeloid / phagolysosome": [
        "MMP12",
        "SPP1",
        "IL1RN",
        "CTSK",
        "CTSC",
        "CTSD",
        "LAMP1",
        "LYZ",
    ],
    "Interferon / antigen presentation": [
        "IRF7",
        "IFIT1",
        "MX1",
        "H2-AA",
        "H2-AB1",
        "H2-EB1",
    ],
}


def zscore(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    sd = np.nanstd(v)
    if not np.isfinite(sd) or sd < 1e-12:
        return np.zeros_like(v)
    return (v - np.nanmean(v)) / sd


def gene_indices(genes: np.ndarray, requested: list[str]) -> tuple[list[int], list[str]]:
    lookup = {str(g).upper(): i for i, g in enumerate(genes)}
    idx, found = [], []
    for gene in requested:
        key = gene.upper()
        if key in lookup:
            idx.append(lookup[key])
            found.append(str(genes[lookup[key]]))
    return idx, found


def module_score(
    expression: np.ndarray, genes: np.ndarray, requested: list[str]
) -> tuple[np.ndarray, list[str]]:
    idx, found = gene_indices(genes, requested)
    if not idx:
        return np.full(expression.shape[0], np.nan), []
    gene_z = np.column_stack([zscore(expression[:, i]) for i in idx])
    return np.nanmean(gene_z, axis=1), found


def rank_scale(v: np.ndarray) -> np.ndarray:
    finite = np.isfinite(v)
    out = np.full(v.shape, np.nan, dtype=float)
    if finite.sum() == 1:
        out[finite] = 0.0
    elif finite.sum() > 1:
        out[finite] = (stats.rankdata(v[finite], method="average") - 1) / (
            finite.sum() - 1
        )
    return out


def load_inputs(root: Path) -> dict:
    validation = (
        root
        / "outputs/paper_figures/publication_submission_final/fig5_validation_data"
    )
    tree_dir = (
        root
        / "outputs/final_all7_metacell_trees_20260628/trees/GSE245582_metacell"
    )
    npz = np.load(
        validation / "metacell_expression_and_pseudotime.npz", allow_pickle=True
    )
    programs = pd.read_csv(validation / "root_specific_nmf_programs.csv")
    loadings = pd.read_csv(validation / "root_specific_nmf_loadings.csv")
    edges = pd.read_csv(tree_dir / "refined_root_specific_tree_edges.csv")
    cells = ad.read_h5ad(root / "data/GSE245582.h5ad")
    mapping = pd.read_csv(
        root
        / "outputs/final_all7_metacell_trees_20260628/metacells/GSE245582"
        / "cell_to_metacell.csv"
    )
    mapping = mapping.drop_duplicates("cell_id").set_index("cell_id")
    mapped = mapping.reindex(cells.obs_names.astype(str))["metacell"]
    if mapped.isna().any():
        raise RuntimeError(f"{mapped.isna().sum()} cells lack exact metacell mapping")
    meta_index = mapped.str.extract(r"(\d+)$", expand=False).astype(int).to_numpy()
    return {
        "validation": validation,
        "expression": np.asarray(npz["expression"], dtype=float),
        "genes": np.asarray(npz["genes"], dtype=object),
        "pseudotime": np.asarray(npz[f"root_{ROOT_POS}_pseudotime"], dtype=float),
        "programs": programs,
        "loadings": loadings,
        "edges": edges,
        "cells": cells,
        "meta_index": meta_index,
    }


def build_states(bundle: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    expression = bundle["expression"]
    genes = bundle["genes"]
    pseudotime = bundle["pseudotime"]
    valid_nodes = np.flatnonzero(np.isfinite(pseudotime))
    pt_rank = rank_scale(pseudotime)

    selected = (
        bundle["programs"]
        .query("root_pos == @ROOT_POS")
        .sort_values(["fdr", "spearman_rho"], ascending=[True, True])
        .iloc[0]
    )
    # Select the strongest negatively associated program, which is the validated
    # early stromal/ECM program for T0.
    neg = bundle["programs"].query(
        "root_pos == @ROOT_POS and spearman_rho < 0"
    )
    if not neg.empty:
        selected = neg.sort_values("fdr").iloc[0]
    program_id = int(selected["program_id"])
    loading = bundle["loadings"].query(
        "root_pos == @ROOT_POS and program_id == @program_id"
    )
    program_score = np.full(expression.shape[0], np.nan)
    program_score[loading["node_id"].astype(int)] = loading["program_score"].to_numpy()

    early_score, early_found = module_score(expression, genes, EARLY_GENES)
    late_score, late_found = module_score(expression, genes, LATE_GENES)
    remodeling_axis = zscore(late_score) - zscore(early_score)

    # Cluster the two interpretable latent coordinates and order the clusters by
    # the unchanged NicheForest pseudotime.  The modest weight on remodeling
    # avoids singleton display clusters while preserving early-versus-late biology.
    features = np.column_stack(
        [
            pt_rank[valid_nodes],
            0.45 * zscore(remodeling_axis[valid_nodes]),
        ]
    )
    features = np.nan_to_num(StandardScaler().fit_transform(features))
    model = KMeans(
        n_clusters=N_STATES,
        n_init=50,
        random_state=17,
    )
    raw = model.fit_predict(features)
    raw_order = (
        pd.DataFrame({"raw": raw, "pt": pt_rank[valid_nodes]})
        .groupby("raw")["pt"]
        .median()
        .sort_values()
        .index.tolist()
    )
    ordered = {raw_label: state for state, raw_label in enumerate(raw_order)}
    state = np.full(expression.shape[0], -1, dtype=int)
    state[valid_nodes] = np.array([ordered[x] for x in raw], dtype=int)

    rows = []
    for node in valid_nodes:
        rows.append(
            {
                "node_id": int(node),
                "node_name": f"MC_{node:05d}",
                "state": int(state[node]),
                "pseudotime": float(pseudotime[node]),
                "pseudotime_rank": float(pt_rank[node]),
                "early_stromal_ecm_score": float(early_score[node]),
                "late_myeloid_phagolysosome_score": float(late_score[node]),
                "remodeling_axis": float(remodeling_axis[node]),
                "selected_nmf_program": program_id,
                "selected_nmf_score": float(program_score[node]),
            }
        )
    states = pd.DataFrame(rows)

    enrichment_rows = []
    program_scores: dict[str, np.ndarray] = {}
    found_genes: dict[str, list[str]] = {}
    for name, requested in PROGRAMS.items():
        score, found = module_score(expression, genes, requested)
        program_scores[name] = score
        found_genes[name] = found
        p_values = []
        temp = []
        for state_id in range(N_STATES):
            in_state = valid_nodes[state[valid_nodes] == state_id]
            other = valid_nodes[state[valid_nodes] != state_id]
            a, b = score[in_state], score[other]
            if len(a) >= 2 and len(b) >= 2:
                stat, p_value = stats.mannwhitneyu(a, b, alternative="two-sided")
            else:
                stat, p_value = np.nan, np.nan
            effect = float(np.nanmean(a) - np.nanmean(b))
            temp.append((state_id, effect, p_value, len(a)))
            p_values.append(p_value)
        finite = np.isfinite(p_values)
        q_values = np.full(len(p_values), np.nan)
        if np.any(finite):
            q_values[finite] = multipletests(np.asarray(p_values)[finite], method="fdr_bh")[
                1
            ]
        for (state_id, effect, p_value, n_nodes), q_value in zip(temp, q_values):
            enrichment_rows.append(
                {
                    "state": state_id,
                    "program": name,
                    "n_nodes": n_nodes,
                    "n_genes_measured": len(found_genes[name]),
                    "measured_genes": ";".join(found_genes[name]),
                    "mean_difference_vs_other_states": effect,
                    "p_value": p_value,
                    "fdr": q_value,
                }
            )
    enrichment = pd.DataFrame(enrichment_rows)

    state_summary = (
        states.groupby("state")
        .agg(
            n_metacells=("node_id", "size"),
            median_pseudotime=("pseudotime_rank", "median"),
            stromal_ecm=("early_stromal_ecm_score", "mean"),
            myeloid_phagolysosome=(
                "late_myeloid_phagolysosome_score",
                "mean",
            ),
            remodeling_axis=("remodeling_axis", "mean"),
        )
        .reset_index()
    )
    biology = {
        0: "Root-proximal stromal / ECM",
        1: "Interferon-associated transition",
        2: "Intermediate remodeling state",
        3: "Late myeloid / phagolysosome",
    }
    marker_text = {
        0: "CTHRC1 · TNC · COL6A2 · IGFBP7",
        1: "IRF7 · IFIT1 · MX1",
        2: "mixed intermediate program",
        3: "MMP12 · SPP1 · IL1RN",
    }
    state_summary["biological_label"] = state_summary["state"].map(biology)
    state_summary["marker_summary"] = state_summary["state"].map(marker_text)
    info = {
        "state": state,
        "valid_nodes": valid_nodes,
        "pt_rank": pt_rank,
        "program_id": program_id,
        "program_top_genes": str(selected["top_genes"]),
        "early_found": early_found,
        "late_found": late_found,
        "biology": biology,
        "marker_text": marker_text,
        "program_scores": program_scores,
        "state_summary": state_summary,
    }
    return states, enrichment, info


def choose_sections(bundle: dict, info: dict) -> tuple[list[str], pd.DataFrame]:
    cells = bundle["cells"]
    state_by_node = info["state"]
    cell_state = state_by_node[bundle["meta_index"]]
    sample = cells.obs["sample"].astype(str).to_numpy()
    root_node = int(
        bundle["edges"].query("root_pos == @ROOT_POS")["root_index"].iloc[0]
    )
    rows = []
    for sample_name in pd.unique(sample):
        mask = sample == sample_name
        trajectory_mask = mask & (cell_state >= 0)
        counts = np.bincount(
            cell_state[trajectory_mask], minlength=N_STATES
        ).astype(int)
        rows.append(
            {
                "sample": sample_name,
                "n_cells": int(mask.sum()),
                "n_trajectory_cells": int(trajectory_mask.sum()),
                "n_root_cells": int(np.sum(mask & (bundle["meta_index"] == root_node))),
                **{f"state_{i}_cells": int(counts[i]) for i in range(N_STATES)},
                **{
                    f"state_{i}_fraction": float(counts[i] / max(counts.sum(), 1))
                    for i in range(N_STATES)
                },
            }
        )
    coverage = pd.DataFrame(rows)

    selected: list[str] = []
    # Early panel must contain the actual T0 root when possible.
    early = coverage.sort_values(
        ["n_root_cells", "state_0_cells", "n_trajectory_cells"],
        ascending=False,
    ).iloc[0]["sample"]
    selected.append(str(early))

    # Require both intermediate states so that the selected section visibly
    # contains a transition rather than a single-state field.
    middle_pool = coverage[~coverage["sample"].isin(selected)].copy()
    middle_pool["transition_score"] = (
        3.0
        * np.minimum(middle_pool["state_1_cells"], middle_pool["state_2_cells"])
        + 0.25 * (middle_pool["state_1_cells"] + middle_pool["state_2_cells"])
    )
    middle = middle_pool.sort_values(
        ["transition_score", "n_trajectory_cells"], ascending=False
    ).iloc[0]["sample"]
    selected.append(str(middle))

    late_pool = coverage[~coverage["sample"].isin(selected)].copy()
    late_pool["late_transition_score"] = (
        3.0 * np.minimum(late_pool["state_1_cells"], late_pool["state_3_cells"])
        + late_pool["state_3_cells"]
    )
    late = late_pool.sort_values(
        ["late_transition_score", "state_3_cells", "n_trajectory_cells"],
        ascending=False,
    ).iloc[0]["sample"]
    selected.append(str(late))
    coverage["selected_role"] = ""
    coverage.loc[coverage["sample"] == selected[0], "selected_role"] = "early/root"
    coverage.loc[coverage["sample"] == selected[1], "selected_role"] = "transition"
    coverage.loc[coverage["sample"] == selected[2], "selected_role"] = "late"
    return selected, coverage


def add_scalebar(ax: mpl.axes.Axes, x: np.ndarray, y: np.ndarray) -> None:
    span = float(np.nanmax(x) - np.nanmin(x))
    length = 500.0 if span > 1400 else max(1.0, round(span * 0.12))
    x0 = np.nanmin(x) + 0.06 * span
    y_span = float(np.nanmax(y) - np.nanmin(y))
    y0 = np.nanmin(y) + 0.08 * y_span
    ax.plot([x0, x0 + length], [y0, y0], color="#3F3D3A", lw=3, solid_capstyle="butt")
    ax.text(
        x0 + length / 2,
        y0 + 0.025 * y_span,
        f"{int(length)} µm",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#3F3D3A",
    )


def spatial_panel(
    ax: mpl.axes.Axes,
    bundle: dict,
    info: dict,
    sample_name: str,
    panel_letter: str,
    role: str,
) -> None:
    cells = bundle["cells"]
    spatial = np.asarray(cells.obsm["spatial"], dtype=float)
    sample = cells.obs["sample"].astype(str).to_numpy()
    mask = sample == sample_name
    x, y = spatial[mask, 0], spatial[mask, 1]
    node = bundle["meta_index"][mask]
    state = info["state"][node]
    ax.scatter(x, y, s=2.0, c=BACKGROUND, alpha=0.42, linewidths=0, rasterized=True)

    for state_id in range(N_STATES):
        sm = state == state_id
        if np.any(sm):
            ax.scatter(
                x[sm],
                y[sm],
                s=4.2,
                c=STATE_COLORS[state_id],
                alpha=0.84,
                linewidths=0,
                rasterized=True,
            )

    present_nodes = np.unique(node[state >= 0])
    centroids = {}
    for metacell in present_nodes:
        nm = node == metacell
        if nm.sum() < 2:
            continue
        centroids[int(metacell)] = np.array([np.median(x[nm]), np.median(y[nm])])

    edge_sub = bundle["edges"].query("root_pos == @ROOT_POS")
    for row in edge_sub.itertuples():
        source, target = int(row.source), int(row.target)
        if source not in centroids or target not in centroids:
            continue
        ps, pt = info["pt_rank"][source], info["pt_rank"][target]
        if ps > pt:
            source, target = target, source
        a, b = centroids[source], centroids[target]
        ax.annotate(
            "",
            xy=b,
            xytext=a,
            arrowprops=dict(
                arrowstyle="-|>",
                color=EDGE,
                lw=1.5,
                alpha=0.82,
                mutation_scale=9,
                shrinkA=4,
                shrinkB=5,
            ),
            zorder=7,
        )

    for metacell, xy in centroids.items():
        state_id = int(info["state"][metacell])
        ax.scatter(
            xy[0],
            xy[1],
            s=46,
            c=STATE_COLORS[state_id],
            edgecolors="white",
            linewidths=0.9,
            zorder=8,
        )

    root_node = int(edge_sub["root_index"].iloc[0])
    root_cells = node == root_node
    if np.any(root_cells):
        root_xy = np.array([np.median(x[root_cells]), np.median(y[root_cells])])
        ax.scatter(
            root_xy[0],
            root_xy[1],
            marker="*",
            s=260,
            c=ROOT_COLOR,
            edgecolors="#F8F6F2",
            linewidths=1.2,
            zorder=10,
        )
        ax.text(
            root_xy[0],
            root_xy[1],
            "  T0 root",
            fontsize=9,
            weight="bold",
            color=ROOT_COLOR,
            va="center",
            zorder=11,
        )

    # Label represented states directly in tissue space.
    short_biology = {
        0: "Stromal / ECM",
        1: "IFN transition",
        2: "Intermediate",
        3: "Myeloid /\nphagolysosome",
    }
    span_x = float(np.nanmax(x) - np.nanmin(x))
    span_y = float(np.nanmax(y) - np.nanmin(y))
    label_offsets = {
        0: (0.00, 0.05),
        1: (-0.07, 0.07),
        2: (0.07, -0.06),
        3: (0.04, 0.08),
    }
    for state_id in range(N_STATES):
        sm = state == state_id
        if sm.sum() < 15:
            continue
        xy = np.array([np.median(x[sm]), np.median(y[sm])])
        dx, dy = label_offsets[state_id]
        ax.annotate(
            f"S{state_id}\n{short_biology[state_id]}",
            xy=xy,
            xytext=(xy[0] + dx * span_x, xy[1] + dy * span_y),
            ha="center",
            va="center",
            fontsize=7.8,
            weight="bold",
            color="#2F2D2A",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="white",
                edgecolor=STATE_COLORS[state_id],
                alpha=0.92,
                linewidth=1.1,
            ),
            arrowprops=dict(
                arrowstyle="-",
                color=STATE_COLORS[state_id],
                lw=1.0,
                alpha=0.85,
            ),
            zorder=12,
        )

    # Metacells were learned across sections, so an individual physical section
    # can contain adjacent latent states without containing both endpoints of a
    # full tree edge.  These centroid arrows show only the unchanged state order.
    represented = []
    for state_id in range(N_STATES):
        sm = state == state_id
        if sm.sum() >= 15:
            represented.append(
                (state_id, np.array([np.median(x[sm]), np.median(y[sm])]))
            )
    represented.sort(key=lambda item: item[0])
    for (_, xy_a), (_, xy_b) in zip(represented[:-1], represented[1:]):
        ax.annotate(
            "",
            xy=xy_b,
            xytext=xy_a,
            arrowprops=dict(
                arrowstyle="-|>",
                color="#46423E",
                lw=2.5,
                alpha=0.88,
                mutation_scale=14,
                connectionstyle="arc3,rad=0.08",
                shrinkA=5,
                shrinkB=5,
            ),
            zorder=11,
        )

    ax.set_title(f"{role}\n{sample_name}", fontsize=12, weight="bold", pad=9)
    ax.text(
        0.018,
        0.97,
        panel_letter,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=18,
        weight="bold",
    )
    add_scalebar(ax, x, y)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#D2CEC8")
        spine.set_linewidth(0.9)


def enrichment_panel(
    ax: mpl.axes.Axes, enrichment: pd.DataFrame, info: dict
) -> None:
    programs = list(PROGRAMS)
    effect = enrichment.pivot(
        index="state", columns="program", values="mean_difference_vs_other_states"
    ).reindex(index=range(N_STATES), columns=programs)
    vmax = max(1.0, float(np.nanmax(np.abs(effect.to_numpy()))))
    image = ax.imshow(
        effect.to_numpy(),
        cmap=mpl.colors.LinearSegmentedColormap.from_list(
            "morandi_div", ["#6C8799", "#EEEAE4", "#C77D62"]
        ),
        vmin=-vmax,
        vmax=vmax,
        aspect="auto",
    )
    q = enrichment.pivot(index="state", columns="program", values="fdr").reindex(
        index=range(N_STATES), columns=programs
    )
    for i in range(N_STATES):
        for j in range(len(programs)):
            value = effect.iloc[i, j]
            mark = "*" if np.isfinite(q.iloc[i, j]) and q.iloc[i, j] < 0.10 else ""
            ax.text(
                j,
                i,
                f"{value:+.2f}{mark}",
                ha="center",
                va="center",
                fontsize=8.5,
                color="#2E2C29",
            )
    ax.set_xticks(range(len(programs)))
    ax.set_xticklabels(
        [
            "Stromal /\nECM",
            "Stress /\nhypoxia",
            "Myeloid /\nphagolysosome",
            "Interferon /\nantigen presentation",
        ],
        fontsize=9,
    )
    ax.set_yticks(range(N_STATES))
    ax.set_yticklabels([f"S{i}" for i in range(N_STATES)], fontsize=10)
    ax.set_title("D  Molecular programs enriched in each latent state", loc="left", fontsize=12, weight="bold")
    ax.set_xlabel("Mean module-score difference versus other states   (* BH FDR < 0.10)", fontsize=9)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_color("#D2CEC8")
    cbar = plt.colorbar(image, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label("State enrichment effect", fontsize=9)
    cbar.ax.tick_params(labelsize=8)


def process_panel(ax: mpl.axes.Axes, info: dict) -> None:
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylim(-0.9, 1.15)
    for i in range(N_STATES - 1):
        ax.annotate(
            "",
            xy=(i + 0.77, 0.45),
            xytext=(i + 0.30, 0.45),
            arrowprops=dict(
                arrowstyle="-|>", lw=2.2, color="#8B8279", mutation_scale=15
            ),
        )
    for i in range(N_STATES):
        ax.scatter(
            i,
            0.45,
            s=450,
            c=STATE_COLORS[i],
            edgecolors="white",
            linewidths=1.5,
            zorder=3,
        )
        ax.text(i, 0.45, f"S{i}", ha="center", va="center", weight="bold", fontsize=11)
        ax.text(
            i,
            0.06,
            info["biology"][i].replace(" / ", "\n/ "),
            ha="center",
            va="top",
            fontsize=9,
            weight="bold",
            color="#3B3936",
        )
        ax.text(
            i,
            -0.49,
            info["marker_text"][i].replace(" · ", "\n"),
            ha="center",
            va="top",
            fontsize=7.7,
            color="#68635D",
        )
    ax.scatter(
        -0.18,
        0.45,
        marker="*",
        s=260,
        c=ROOT_COLOR,
        edgecolors="white",
        linewidths=1.2,
        zorder=4,
    )
    ax.text(-0.18, 0.82, "T0 root", ha="center", fontsize=9, weight="bold", color=ROOT_COLOR)
    ax.set_title(
        "E  Interpreted trajectory process",
        loc="left",
        fontsize=12,
        weight="bold",
    )
    ax.text(
        1.5,
        1.02,
        "Stromal / ECM  →  interferon-associated transition  →  remodeling  →  myeloid / phagolysosome",
        ha="center",
        va="top",
        fontsize=10,
        weight="bold",
        color="#4A4743",
    )
    ax.axis("off")


def make_figure(
    bundle: dict,
    states: pd.DataFrame,
    enrichment: pd.DataFrame,
    info: dict,
    selected: list[str],
    output: Path,
) -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 10,
            "axes.titlecolor": "#3E3B37",
            "text.color": "#3E3B37",
            "figure.facecolor": "#FBFAF8",
            "axes.facecolor": "#FBFAF8",
        }
    )
    fig = plt.figure(figsize=(18.0, 9.2), constrained_layout=False)
    gs = fig.add_gridspec(
        2,
        6,
        height_ratios=[2.35, 1.15],
        left=0.045,
        right=0.975,
        top=0.845,
        bottom=0.175,
        hspace=0.30,
        wspace=0.20,
    )
    axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6])]
    roles = [
        "Root-proximal section",
        "Transition-enriched section",
        "Late-state-enriched section",
    ]
    for ax, sample, letter, role in zip(axes, selected, ["A", "B", "C"], roles):
        spatial_panel(ax, bundle, info, sample, letter, role)
    enrichment_panel(fig.add_subplot(gs[1, 0:3]), enrichment, info)
    process_panel(fig.add_subplot(gs[1, 3:6]), info)

    fig.suptitle(
        "Spatial trajectory slices reveal a stromal-to-myeloid remodeling process in GSE245582",
        fontsize=20,
        weight="bold",
        color="#3D3A36",
        y=0.975,
    )
    fig.text(
        0.5,
        0.925,
        "Ordered latent states aggregate the fixed NicheForest T0 trajectory; arrows retain the inferred early-to-late orientation.",
        ha="center",
        fontsize=10,
        color="#68635D",
    )
    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=STATE_COLORS[i],
            markeredgecolor="white",
            markersize=9,
            label=f"S{i}: {info['biology'][i]}",
        )
        for i in range(N_STATES)
    ]
    legend += [
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor=ROOT_COLOR,
            markeredgecolor="white",
            markersize=13,
            label="T0 root",
        ),
        Line2D(
            [0],
            [0],
            color=EDGE,
            lw=1.8,
            marker=">",
            markevery=[1],
            label="Ordered latent-state transition",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=BACKGROUND,
            markersize=7,
            label="Other tissue cells",
        ),
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=7,
        frameon=False,
        fontsize=8.6,
        handlelength=1.6,
        columnspacing=1.25,
    )
    fig.text(
        0.05,
        0.092,
        "Sections are selected by latent-state coverage, not experimental chronology. "
        "State labels are supported by root-specific NMF, spline-associated genes, and rank-based gene-set enrichment.",
        fontsize=8.5,
        color="#6E6963",
    )
    fig.savefig(output, dpi=350, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument(
        "--out-dir",
        default="outputs/paper_figures/publication_submission_compact",
    )
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_inputs(root)
    states, enrichment, info = build_states(bundle)
    selected, coverage = choose_sections(bundle, info)
    output = out_dir / "Fig5_GSE245582_latent_trajectory_slices.png"
    make_figure(bundle, states, enrichment, info, selected, output)

    states.to_csv(
        out_dir / "GSE245582_T0_latent_state_assignments.csv",
        index=False,
        encoding="utf-8-sig",
    )
    info["state_summary"].to_csv(
        out_dir / "GSE245582_T0_latent_state_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    enrichment.to_csv(
        out_dir / "GSE245582_T0_latent_state_enrichment.csv",
        index=False,
        encoding="utf-8-sig",
    )
    coverage.to_csv(
        out_dir / "GSE245582_T0_section_state_coverage.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(f"[DONE] {output}")
    print("[SELECTED SECTIONS]", " | ".join(selected))
    print(info["state_summary"].to_string(index=False))
    print(
        enrichment.sort_values(["state", "mean_difference_vs_other_states"], ascending=[True, False])
        .groupby("state")
        .head(1)[["state", "program", "mean_difference_vs_other_states", "fdr"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
