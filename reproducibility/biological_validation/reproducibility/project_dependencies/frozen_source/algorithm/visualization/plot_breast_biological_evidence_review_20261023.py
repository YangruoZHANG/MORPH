"""Evidence review figure using unchanged trees and verified author labels."""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/Manuscript_method_biology_alignment_20261022"
P6 = ROOT / "outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast"
COLORS = {"CD4 T": "#477DB2", "CD8 T": "#2E9F94", "B": "#8D72B3", "Myeloid / DC": "#D39A55", "Tumor": "#C55068", "Stromal": "#8C9E89", "Hybrid annotation": "#C797B4", "Other / unlabeled": "#D3D9DE"}


def collapse(label):
    if label == "CD4+_T_Cells": return "CD4 T"
    if label == "CD8+_T_Cells": return "CD8 T"
    if label == "B_Cells": return "B"
    if label in ["Macrophages_1", "Macrophages_2", "LAMP3+_DCs", "IRF7+_DCs"]: return "Myeloid / DC"
    if label in ["Invasive_Tumor", "Prolif_Invasive_Tumor", "DCIS_1", "DCIS_2"]: return "Tumor"
    if label == "Stromal": return "Stromal"
    if "Hybrid" in label: return "Hybrid annotation"
    return "Other / unlabeled"


plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
contract = {"conclusion": "Fixed root-conditioned structures describe immune-rich and tumor-interface programs with changing cell composition; the panels do not establish cell-type conversion.", "archetype": "asymmetric mixed-modality figure", "backend": "python", "width_mm": 188, "height_mm": 239, "exports": ["png", "pdf", "svg"], "identity_source": "original-paper supervised annotations, verified against all original counts", "biological_replicates": 1, "stage_definition": "three equal-metacell rank bins within each frozen branch", "spatial_display": "actual raw cells within 150 micrometers of the selected existing fine edges; nearby nonmembers are light background; tumor context is highlighted", "quantification": "all fixed nodes and represented cells retained in bar/heatmap summaries; no spatial crop applied to quantification", "trajectory_display": "existing 130-edge connected display; black arrows are rooted structural order; three connector-only edges dashed orange"}
(OUT / "BIOLOGICAL_REVIEW_FIGURE_CONTRACT.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
cells = pd.read_csv(OUT / "RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv")
features = pd.read_csv(OUT / "ALL_METACELL_MARKER_PROGRAMS.csv").set_index("unit_id")
nodes = pd.read_csv(P6 / "phase_a/T0_STATE_NODE_ASSIGNMENTS.csv")
edges = pd.read_csv(ROOT / "outputs/Current_frozen_figures_corrected_20261021/source_data/local_display_edges.csv")
stages = pd.read_csv(OUT / "BRANCH_STAGE_PROGRAM_AND_TUMOR_CONTEXT.csv")
composition = pd.read_csv(OUT / "BRANCH_STAGE_PUBLISHED_CELL_COMPOSITION.csv")
exposure = pd.read_csv(OUT / "METACELL_TUMOR_NEIGHBORHOOD.csv").set_index("unit_id")
cell_group = cells.published_cell_type.map(collapse)
raw_xy = cells[["spatial_x", "spatial_y"]].to_numpy(float)
xy = features[["spatial_x", "spatial_y"]].to_numpy(float)
fig = plt.figure(figsize=(7.4, 9.4), facecolor="white")
fig.text(.025, .977, "A  Verified cell identity around the fixed tissue trajectories", weight="bold", fontsize=9)
for index, root_id in enumerate(["R0", "R1", "R2"]):
    ax = fig.add_axes([.035 + index * .323, .735, .299, .205])
    local_edges = edges.loc[edges.root_id.eq(root_id)]
    local_nodes = nodes.loc[nodes.root_id.eq(root_id)]
    segments = xy[local_edges[["source", "target"]].to_numpy(int)]
    samples = np.concatenate([segment[0] + np.linspace(0, 1, 12)[:, None] * (segment[1] - segment[0]) for segment in segments])
    nearby = cKDTree(samples).query(raw_xy)[0] <= 150
    member = cells.metacell_id.isin(local_nodes.unit_id).to_numpy()
    background = nearby & ~member
    tumor = cell_group.eq("Tumor").to_numpy()
    ax.scatter(raw_xy[background & ~tumor, 0], raw_xy[background & ~tumor, 1], s=.12, color="#CCD2D7", alpha=.24, linewidths=0, rasterized=True)
    ax.scatter(raw_xy[background & tumor, 0], raw_xy[background & tumor, 1], s=.2, color=COLORS["Tumor"], alpha=.32, linewidths=0, rasterized=True)
    for label, color in COLORS.items():
        show = nearby & member & cell_group.eq(label).to_numpy()
        ax.scatter(raw_xy[show, 0], raw_xy[show, 1], s=.65, color=color, alpha=.8, linewidths=0, rasterized=True)
    main = ~local_edges.connector_only.astype(bool).to_numpy()
    ax.add_collection(LineCollection(segments[main], colors="#17212A", linewidths=.55, zorder=4))
    if (~main).any():
        ax.add_collection(LineCollection(segments[~main], colors="#C7883B", linewidths=.7, linestyles="dashed", zorder=5))
    tau = local_nodes.set_index("node_id").pseudotime.to_dict()
    for row in local_edges.loc[~local_edges.connector_only.astype(bool)].itertuples(index=False):
        a, b = int(row.source), int(row.target)
        if tau[a] > tau[b]: a, b = b, a
        p, q = xy[a], xy[b]
        ax.annotate("", xy=p + .67 * (q-p), xytext=p + .43 * (q-p), arrowprops={"arrowstyle": "-|>", "color": "#17212A", "lw": .55, "mutation_scale": 4.1}, zorder=6)
    anchor = int(local_nodes.loc[local_nodes.is_root.astype(str).str.lower().eq("true")].iloc[0].node_id)
    ax.scatter(*xy[anchor], marker="*", s=38, color="#17212A", edgecolors="white", linewidths=.45, zorder=8)
    used = np.r_[samples, raw_xy[nearby & member]]
    lo, hi = used.min(0), used.max(0)
    pad = np.maximum((hi-lo)*.04, 30)
    ax.set_xlim(lo[0]-pad[0], hi[0]+pad[0]); ax.set_ylim(hi[1]+pad[1], lo[1]-pad[1])
    ax.set_aspect("equal"); ax.axis("off")
    fig.text(.035 + index * .323, .949, f"({index+1}) {root_id}: " + {"R0":"C13", "R1":"C00", "R2":"C21"}[root_id], fontsize=8, weight="bold")
    mean_tumor = exposure.loc[local_nodes.unit_id, "all_tumor_100"].mean()
    fig.text(.035 + index * .323, .718, f"Mean tumor neighborhood: {mean_tumor:.0%}", fontsize=5.7)
fig.legend(handles=[Patch(facecolor=color, label=label) for label,color in COLORS.items()], loc="upper center", bbox_to_anchor=(.52,.698), ncol=4, frameon=False, fontsize=6.1, handlelength=1, columnspacing=1.1)

branches = sorted(stages.branch_id.unique())
order = [(branch, stage) for branch in branches for stage in ["early", "middle", "late"]]
stage_index = pd.MultiIndex.from_tuples(order, names=["branch_id", "stage"])
stages = stages.set_index(["branch_id", "stage"]).reindex(stage_index)
composition["display_group"] = composition.published_cell_type.map(collapse)
values = composition.groupby(["branch_id", "stage", "display_group"]).fraction.sum().unstack("display_group").reindex(stage_index).fillna(0)
fig.text(.025, .649, "B  Published cell composition along each branch", weight="bold", fontsize=9)
bar = fig.add_axes([.11, .492, .81, .134])
x = np.arange(len(order)); bottom = np.zeros(len(order))
for label,color in COLORS.items():
    height = values[label].to_numpy() if label in values else np.zeros(len(order))
    bar.bar(x, height, bottom=bottom, color=color, width=.84, linewidth=0)
    bottom += height
bar.set_ylim(0,1);bar.set_xlim(-.7,len(order)-.3)
bar.set_yticks([0,.5,1]);bar.set_yticklabels(["0","50","100"]);bar.set_ylabel("Cells (%)", fontsize=7)
bar.set_xticks(x);bar.set_xticklabels(["E","M","L"]*len(branches), fontsize=6)
bar.tick_params(axis="x", length=0, pad=2)
for i,branch in enumerate(branches):
    bar.text(i*3+1, -.23, branch.replace("_", " · "), ha="center", transform=bar.get_xaxis_transform(), fontsize=6.5)
    if i:bar.axvline(i*3-.5, color="white", lw=1.3)

fig.text(.025, .436, "C  Measured programs distinguish branch positions", weight="bold", fontsize=9)
programs = [
    ("external_curated::NAIVE_MEMORY_T", "Naive / memory T"),
    ("external_curated::CYTOTOXIC_EFFECTOR", "Cytotoxic effectors"),
    ("external_curated::CHECKPOINT_EXHAUSTION", "Checkpoint program"),
    ("external_curated::PROLIFERATION", "Proliferation"),
    ("external_curated::B_CELL", "B-cell program"),
    ("external_curated::STRESS_RESPONSE", "Stress response"),
    ("Hallmark_2020::G2-M Checkpoint", "G2/M-associated genes"),
    ("Hallmark_2020::Complement", "Complement-associated genes"),
]
matrix = np.asarray([stages[f"P8::{score_id}"].to_numpy(float) for score_id,_ in programs])
heat = fig.add_axes([.225, .234, .69, .171])
image = heat.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-1.5, vmax=1.5)
heat.set_yticks(np.arange(len(programs)));heat.set_yticklabels([label for _,label in programs], fontsize=6.4)
heat.set_xticks(np.arange(len(order)));heat.set_xticklabels(["E","M","L"]*len(branches), fontsize=6)
heat.tick_params(length=0)
for i,branch in enumerate(branches):
    if i:heat.axvline(i*3-.5, color="white", lw=1.1)
    heat.text(i*3+1, -1.05, branch.replace("_", " · "), ha="center", fontsize=6.5)
for spine in heat.spines.values():spine.set_visible(False)
cax = fig.add_axes([.937,.251,.012,.14]);cb=fig.colorbar(image,cax=cax);cb.ax.tick_params(labelsize=5.7);cb.set_label("Mean P8 score",fontsize=6)

fig.text(.025, .171, "D  Tumor context around the same branch positions", weight="bold", fontsize=9)
strip = fig.add_axes([.225,.113,.69,.031])
im = strip.imshow(stages.tumor_neighbor_fraction_100um.to_numpy(float)[None,:], aspect="auto", cmap="Reds",vmin=0,vmax=1)
strip.set_yticks([0]);strip.set_yticklabels(["Tumor cells\nwithin 100 µm"],fontsize=6.4)
strip.set_xticks(np.arange(len(order)));strip.set_xticklabels(["E","M","L"]*len(branches),fontsize=6);strip.tick_params(length=0)
for i in range(1,len(branches)):strip.axvline(i*3-.5,color="white",lw=1.1)
for spine in strip.spines.values():spine.set_visible(False)
scax=fig.add_axes([.937,.113,.012,.031]);sbar=fig.colorbar(im,cax=scax);sbar.set_ticks([0,1]);sbar.set_ticklabels(["0","1"]);sbar.ax.tick_params(labelsize=5.7)
fig.text(.025,.053,"E/M/L: early, middle and late thirds of each fixed branch; summaries are descriptive, from one tissue section.",fontsize=6.2,color="#55616C")
fig.text(.025,.031,"Black arrows: structural order. Orange dashed edges: connectivity-only links. Cell composition does not imply cell-type conversion.",fontsize=6.2,color="#55616C")
for suffix in ["png","pdf","svg"]:
    fig.savefig(OUT / f"Breast_biological_evidence_review.{suffix}", dpi=300, facecolor="white")
plt.close(fig)
print(str(OUT / "Breast_biological_evidence_review.png"), flush=True)
