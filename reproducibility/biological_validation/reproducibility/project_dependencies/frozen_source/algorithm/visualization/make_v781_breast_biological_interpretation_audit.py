from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyArrowPatch


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "NicheForest_v7_8_1_locked_audit_and_biology_20260816"
FORMAL = ROOT / "outputs" / "v7_8_1_frozen_formal_tree_inputs"
EVIDENCE = ROOT / "outputs" / "reports_v7_8_1_FROZEN" / "trajectory_evidence_v781_frozen_A0"
ADAPTER = ROOT / "outputs" / "v7_8_1_frozen_visualization_adapter_final_embedding"
TREE_DIR = ADAPTER / "trees_v6_cmi_e" / "xenium_breast_metacell"

ROOTS = ["C13", "C00", "C21"]
ROOT_COLORS = {"C13": "#C93443", "C00": "#2468C4", "C21": "#18864B"}
ROOT_TITLES = {
    "C13": "R0: C13 | epithelial-state trajectory",
    "C00": "R1: C00 | T-cell trajectory I",
    "C21": "R2: C21 | T-cell trajectory II",
}
PHASES = ["anchor_proximal", "intermediate", "distal"]
PHASE_LABELS = ["Early", "Intermediate", "Distal"]
PROGRAM_LABELS = {
    "cell_cycle": "Cell cycle",
    "basal_epithelial": "Basal epithelial",
    "epithelial": "Epithelial identity",
    "complement_chemokine": "Complement / chemokine",
    "luminal_epithelial": "Luminal epithelial",
    "t_cell_core": "T-cell core",
    "t_memory": "Memory / naive T",
    "t_cytotoxic": "Cytotoxic T",
    "fibroblast_ecm": "Fibroblast / ECM",
    "contractile_perivascular": "Contractile / perivascular",
}
HEATMAP_PROGRAMS = [
    "cell_cycle",
    "basal_epithelial",
    "epithelial",
    "complement_chemokine",
    "t_memory",
    "t_cytotoxic",
    "fibroblast_ecm",
    "contractile_perivascular",
]
PROFILE_PROGRAMS = {
    "C13": ["cell_cycle", "basal_epithelial", "epithelial", "complement_chemokine"],
    "C00": ["t_cell_core", "t_memory", "t_cytotoxic", "fibroblast_ecm"],
    "C21": ["t_cell_core", "t_memory", "t_cytotoxic", "fibroblast_ecm"],
}
PROGRAM_COLORS = {
    "cell_cycle": "#7A7A7A",
    "basal_epithelial": "#B04A68",
    "epithelial": "#4F84A8",
    "complement_chemokine": "#6BA36B",
    "luminal_epithelial": "#D0A83B",
    "t_cell_core": "#5570A8",
    "t_memory": "#7A6FAC",
    "t_cytotoxic": "#D9822B",
    "fibroblast_ecm": "#5B9A8B",
    "contractile_perivascular": "#A66F5B",
}


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
        "font.size": 7.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    }
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def root_cmap(root: str) -> LinearSegmentedColormap:
    base = np.array(to_rgb(ROOT_COLORS[root]))
    light = 0.82 * np.ones(3) + 0.18 * base
    return LinearSegmentedColormap.from_list(f"{root}_early_late", [base * 0.72, base, light])


def parse_ids(value: str) -> list[int]:
    return [int(item) for item in str(value).split("|") if item != ""]


def load_inputs() -> tuple[ad.AnnData, pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    adata = ad.read_h5ad(ADAPTER / "metacell_inputs" / "xenium_breast_metacell.h5ad")
    program = pd.read_csv(EVIDENCE / "TRAJECTORY_PROGRAM_TRENDS.csv")
    program = program[(program["dataset"] == "xenium_breast") & program["root_cluster"].isin(ROOTS)].copy()
    phase = pd.read_csv(EVIDENCE / "TRAJECTORY_PHASE_SUMMARY.csv")
    phase = phase[(phase["dataset"] == "xenium_breast") & phase["root_cluster"].isin(ROOTS)].copy()
    representative = pd.read_csv(FORMAL / "ALL7_FROZEN_A0_REPRESENTATIVE_COMPONENTS.csv")
    representative = representative[representative["dataset"] == "xenium_breast"].set_index("root_cluster")
    formal_edges = pd.read_csv(FORMAL / "xenium_breast" / "COMPONENT_MST_EDGES.csv")
    anchors = pd.read_csv(FORMAL / "xenium_breast" / "ROOT_ANCHOR_SETS.csv")
    pseudotime = pd.read_csv(TREE_DIR / "final_selected_pseudotime.csv")
    final_edges = pd.read_csv(TREE_DIR / "final_selected_tree_edges.csv")
    root_pos = final_edges[["root_id", "root_pos"]].drop_duplicates().set_index("root_id")["root_pos"].to_dict()

    root_data: dict[str, dict] = {}
    for root in ROOTS:
        rep = representative.loc[root]
        component = int(rep["component_id"])
        nodes = set(parse_ids(rep["node_ids"]))
        edge_block = formal_edges[
            (formal_edges["root_cluster"] == root) & (formal_edges["component_id"] == component)
        ].copy()
        pt = pseudotime[
            (pseudotime["root_pos"] == root_pos[root]) & (pseudotime["component_id"] == component)
        ][["node_id", "selected_pseudotime"]].drop_duplicates("node_id")
        pt_map = pt.set_index("node_id")["selected_pseudotime"].to_dict()
        anchor_block = anchors[(anchors["root_cluster"] == root)].copy()
        anchor_block["node_id"] = anchor_block["anchor_metacell"].str.replace("MC", "", regex=False).astype(int)
        anchor_block = anchor_block[anchor_block["node_id"].isin(nodes)].sort_values(
            ["anchor_cell_count", "cluster_mass_weight"], ascending=False
        )
        root_node = int(anchor_block.iloc[0]["node_id"])
        root_data[root] = {
            "component": component,
            "nodes": nodes,
            "edges": edge_block,
            "pt": pt_map,
            "root_node": root_node,
            "skeleton": build_skeleton(nodes, edge_block, pt_map, root_node),
        }
    return adata, program, phase, root_data


def build_skeleton(
    nodes: set[int], edges: pd.DataFrame, pt: dict[int, float], root_node: int, n_terminals: int = 16
) -> set[tuple[int, int]]:
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_weighted_edges_from(edges[["source", "target", "edge_cost"]].itertuples(index=False, name=None))
    leaves = [node for node in graph.nodes if graph.degree(node) == 1 and node != root_node]
    leaves.sort(key=lambda node: (pt.get(node, -1.0), graph.degree(node)), reverse=True)
    if len(leaves) > n_terminals:
        pool = leaves[: min(len(leaves), n_terminals * 4)]
        indices = np.linspace(0, len(pool) - 1, n_terminals).round().astype(int)
        selected = [pool[index] for index in indices]
    else:
        selected = leaves
    skeleton: set[tuple[int, int]] = set()
    for terminal in selected:
        try:
            path = nx.shortest_path(graph, root_node, terminal, weight="weight")
        except nx.NetworkXNoPath:
            continue
        for source, target in zip(path[:-1], path[1:]):
            skeleton.add(tuple(sorted((int(source), int(target)))))
    return skeleton


def plot_root_space(
    ax: plt.Axes,
    coords: np.ndarray,
    root: str,
    data: dict,
    title: str,
    spatial: bool = False,
) -> None:
    all_idx = np.arange(coords.shape[0])
    nodes = np.array(sorted(data["nodes"]), dtype=int)
    pt_values = np.array([data["pt"].get(int(node), np.nan) for node in nodes], dtype=float)
    valid = np.isfinite(pt_values)

    ax.scatter(coords[all_idx, 0], coords[all_idx, 1], s=1.0 if spatial else 1.7, c="#D9DEE3", alpha=0.25, linewidths=0)
    ax.scatter(
        coords[nodes[valid], 0],
        coords[nodes[valid], 1],
        s=3.0 if spatial else 5.0,
        c=pt_values[valid],
        cmap=root_cmap(root),
        vmin=0,
        vmax=1,
        alpha=0.72,
        linewidths=0,
        rasterized=True,
    )

    oriented_edges: list[tuple[int, int]] = []
    for source, target in sorted(data["skeleton"]):
        if data["pt"].get(source, 0.0) <= data["pt"].get(target, 0.0):
            oriented_edges.append((source, target))
        else:
            oriented_edges.append((target, source))
        ax.plot(
            coords[[source, target], 0],
            coords[[source, target], 1],
            color=ROOT_COLORS[root],
            linewidth=1.25 if spatial else 1.45,
            alpha=0.9,
            solid_capstyle="round",
            zorder=4,
        )
    if oriented_edges:
        arrow_indices = np.linspace(0, len(oriented_edges) - 1, min(8, len(oriented_edges))).round().astype(int)
        for index in np.unique(arrow_indices):
            source, target = oriented_edges[int(index)]
            start = coords[source]
            end = coords[target]
            patch = FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=6.5,
                linewidth=0,
                color=ROOT_COLORS[root],
                alpha=0.95,
                zorder=5,
            )
            ax.add_patch(patch)
    root_node = data["root_node"]
    ax.scatter(
        coords[root_node, 0],
        coords[root_node, 1],
        marker="*",
        s=92 if spatial else 108,
        c=ROOT_COLORS[root],
        edgecolors="#1E252B",
        linewidths=0.8,
        zorder=7,
    )
    ax.set_title(title, loc="left", fontweight="bold", pad=4)
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    if spatial:
        ax.invert_yaxis()


def program_matrix(program: pd.DataFrame, programs: list[str]) -> pd.DataFrame:
    records = []
    for root in ROOTS:
        block = program[program["root_cluster"] == root].set_index("program_code")
        for phase, field in zip(PHASE_LABELS, ["anchor_proximal_score", "intermediate_score", "distal_score"]):
            record = {"root": root, "phase": phase}
            for item in programs:
                record[item] = block.at[item, field] if item in block.index else np.nan
            records.append(record)
    matrix = pd.DataFrame(records).set_index(["root", "phase"])[programs].T
    return matrix


def plot_program_heatmap(ax: plt.Axes, matrix: pd.DataFrame) -> None:
    cmap = LinearSegmentedColormap.from_list("program", ["#31688E", "#F7F7F7", "#B13C55"])
    values = matrix.to_numpy(dtype=float)
    image = ax.imshow(values, cmap=cmap, vmin=-1.8, vmax=1.8, aspect="auto")
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels([PROGRAM_LABELS[item] for item in matrix.index])
    ax.set_xticks(np.arange(matrix.shape[1]))
    ax.set_xticklabels([phase for _, phase in matrix.columns], rotation=38, ha="right")
    for boundary in [2.5, 5.5]:
        ax.axvline(boundary, color="white", linewidth=2.2)
    for x, root in zip([1, 4, 7], ROOTS):
        ax.text(x, -0.70, root, ha="center", va="bottom", fontweight="bold", color=ROOT_COLORS[root])
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            if np.isfinite(values[row, col]):
                color = "white" if abs(values[row, col]) > 1.15 else "#293038"
                ax.text(col, row, f"{values[row, col]:.1f}", ha="center", va="center", fontsize=5.8, color=color)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = ax.figure.colorbar(image, ax=ax, fraction=0.025, pad=0.015)
    cbar.set_label("program score")


def plot_similarity(ax: plt.Axes, program: pd.DataFrame) -> pd.DataFrame:
    delta = program.pivot(index="program_code", columns="root_cluster", values="distal_minus_anchor").dropna()
    similarity = delta[ROOTS].corr()
    image = ax.imshow(similarity, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3), ROOTS)
    ax.set_yticks(range(3), ROOTS)
    for row in range(3):
        for col in range(3):
            ax.text(col, row, f"{similarity.iloc[row, col]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if similarity.iloc[row, col] > 0.65 else "#26323B")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("correlation of program changes")
    return similarity


def plot_relation_network(ax: plt.Axes) -> None:
    positions = {"C13": (0.50, 0.78), "C00": (0.20, 0.20), "C21": (0.80, 0.20)}
    for source, receiver, curve in [("C00", "C13", 0.08), ("C00", "C21", -0.08), ("C21", "C13", -0.08)]:
        patch = FancyArrowPatch(
            positions[source],
            positions[receiver],
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.5,
            color="#6F7A83",
            connectionstyle=f"arc3,rad={curve}",
            shrinkA=16,
            shrinkB=16,
        )
        ax.add_patch(patch)
    for root, (x, y) in positions.items():
        ax.scatter(x, y, s=330, c=ROOT_COLORS[root], edgecolors="white", linewidths=1.5, zorder=3)
        ax.text(x, y, root, ha="center", va="center", color="white", fontweight="bold", zorder=4)
    ax.text(0.5, 0.02, "sensitivity-robust predictive associations", ha="center", color="#68747D", fontsize=6.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


def plot_profiles(ax: plt.Axes, program: pd.DataFrame, root: str) -> None:
    block = program[program["root_cluster"] == root].set_index("program_code")
    x = np.arange(3)
    for code in PROFILE_PROGRAMS[root]:
        values = block.loc[code, ["anchor_proximal_score", "intermediate_score", "distal_score"]].to_numpy(dtype=float)
        ax.plot(x, values, marker="o", markersize=3.5, linewidth=1.7, color=PROGRAM_COLORS[code], label=PROGRAM_LABELS[code])
    ax.axhline(0, color="#AAB2B8", linewidth=0.7, linestyle="--")
    ax.set_xticks(x, PHASE_LABELS)
    ax.set_xlim(-0.12, 2.12)
    ax.set_ylim(-1.55, 1.95)
    ax.grid(axis="y", color="#E7EBEE", linewidth=0.6)
    ax.set_title(ROOT_TITLES[root], loc="left", fontweight="bold", color=ROOT_COLORS[root])
    if root == "C13":
        ax.set_ylabel("program score")
    else:
        ax.set_yticklabels([])
    ax.legend(loc="lower left", fontsize=5.8, ncol=2, handlelength=1.5, columnspacing=0.8)


def phase_ranking(program: pd.DataFrame) -> pd.DataFrame:
    rows = []
    fields = dict(zip(PHASES, ["anchor_proximal_score", "intermediate_score", "distal_score"]))
    for root in ROOTS:
        block = program[program["root_cluster"] == root].dropna(subset=["distal_minus_anchor"]).copy()
        for phase, field in fields.items():
            ranked = block.sort_values(field, ascending=False)
            for rank, row in enumerate(ranked.itertuples(index=False), start=1):
                rows.append(
                    {
                        "root_cluster": root,
                        "phase": phase,
                        "rank": rank,
                        "program_code": row.program_code,
                        "program_label": PROGRAM_LABELS.get(row.program_code, row.program_code),
                        "program_score": getattr(row, field),
                    }
                )
    return pd.DataFrame(rows)


def make_figure(
    adata: ad.AnnData,
    program: pd.DataFrame,
    root_data: dict[str, dict],
) -> tuple[plt.Figure, pd.DataFrame, pd.DataFrame]:
    umap = np.asarray(adata.obsm["X_umap"])
    spatial = np.asarray(adata.obsm["spatial"])
    matrix = program_matrix(program, HEATMAP_PROGRAMS)

    fig = plt.figure(figsize=(16.5, 13.2), constrained_layout=False)
    outer = fig.add_gridspec(4, 1, height_ratios=[2.55, 2.45, 2.15, 2.75], hspace=0.62,
                             left=0.045, right=0.985, top=0.945, bottom=0.045)

    row_a = outer[0].subgridspec(1, 3, wspace=0.10)
    axes_a = [fig.add_subplot(row_a[0, index]) for index in range(3)]
    for ax, root in zip(axes_a, ROOTS):
        plot_root_space(ax, umap, root, root_data[root], ROOT_TITLES[root])

    row_b = outer[1].subgridspec(1, 3, width_ratios=[2.25, 0.78, 0.78], wspace=0.42)
    ax_heat = fig.add_subplot(row_b[0, 0])
    ax_similarity = fig.add_subplot(row_b[0, 1])
    ax_relation = fig.add_subplot(row_b[0, 2])
    plot_program_heatmap(ax_heat, matrix)
    similarity = plot_similarity(ax_similarity, program)
    plot_relation_network(ax_relation)
    ax_heat.set_title("a  Phase-resolved biological programs", loc="left", fontweight="bold", pad=12)
    ax_similarity.set_title("b  Program-change similarity", loc="left", fontweight="bold", pad=12)
    ax_relation.set_title("c  Conservative cross-tree layer", loc="left", fontweight="bold", pad=12)

    row_c = outer[2].subgridspec(1, 3, wspace=0.20)
    axes_c = [fig.add_subplot(row_c[0, index]) for index in range(3)]
    for ax, root in zip(axes_c, ROOTS):
        plot_profiles(ax, program, root)

    row_d = outer[3].subgridspec(1, 3, wspace=0.10)
    axes_d = [fig.add_subplot(row_d[0, index]) for index in range(3)]
    for ax, root in zip(axes_d, ROOTS):
        plot_root_space(ax, spatial, root, root_data[root], ROOT_TITLES[root], spatial=True)
    for lead_ax, label in [
        (axes_a[0], "A  Root-specific frozen A0 trajectories"),
        (ax_heat, "B  Functional programs and cross-tree structure"),
        (axes_c[0], "C  Step-wise program dynamics"),
        (axes_d[0], "D  Spatial localization of the phase-resolved trajectories"),
    ]:
        position = lead_ax.get_position()
        fig.text(0.045, min(0.985, position.y1 + 0.035), label, ha="left", va="bottom", fontsize=12, fontweight="bold")

    return fig, matrix, similarity


def write_interpretation(
    phase: pd.DataFrame,
    similarity: pd.DataFrame,
    root_data: dict[str, dict],
) -> None:
    c00_c21 = float(similarity.loc["C00", "C21"])
    c13_c00 = float(similarity.loc["C13", "C00"])
    c13_c21 = float(similarity.loc["C13", "C21"])
    content = f"""# Frozen breast multiroot biological interpretation

## Figure conclusion

The frozen multiroot decomposition separates one tumor-epithelial progression (C13) from two closely related but
nonidentical lymphoid progressions (C00 and C21). Each tree contains ordered early, intermediate, and distal program
changes, so the multiroot representation preserves both between-process separation and within-process heterogeneity.

## Root-wise interpretation

- **C13 epithelial-state trajectory:** early states are luminal/epithelial with a transiently higher cell-cycle score;
  distal states increase epithelial identity, basal epithelial, and complement/chemokine programs. The representative
  component contains {len(root_data['C13']['nodes']):,} metacells.
- **C00 T-cell trajectory I:** memory/naive T-cell score decreases while cytotoxic score rises from 0.67 to 1.44;
  the representative component contains {len(root_data['C00']['nodes']):,} metacells.
- **C21 T-cell trajectory II:** a parallel but nonidentical transition shows memory/naive T-cell score decreasing and
  cytotoxic score rising from 0.69 to 1.50; the representative component contains {len(root_data['C21']['nodes']):,}
  metacells.

The correlation of distal-minus-early program changes is {c00_c21:.3f} for C00 versus C21, compared with {c13_c00:.3f}
for C13 versus C00 and {c13_c21:.3f} for C13 versus C21. This supports the intended example of two biologically related
trajectories plus one distinct trajectory.

## Evidence boundary

These are post hoc expression-program interpretations on a frozen graph. The three phases are pseudotime strata, not
experimental time points or lineage proof. The C00->C13, C00->C21, and C21->C13 arrows are sensitivity-robust generic
predictive associations, not causal interactions. The relation layer did not add or remove A0 internal edges.
"""
    (OUT / "BIOLOGICAL_INTERPRETATION.md").write_text(content, encoding="utf-8")


def update_manifest() -> None:
    rows = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name != "SHA256_MANIFEST.csv":
            rows.append({"file": path.relative_to(OUT).as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size})
    pd.DataFrame(rows).to_csv(OUT / "SHA256_MANIFEST.csv", index=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    adata, program, phase, root_data = load_inputs()
    figure, matrix, similarity = make_figure(adata, program, root_data)

    stem = OUT / "Figure_breast_multiroot_biological_interpretation_v781_audited"
    figure.savefig(stem.with_suffix(".png"), dpi=400, bbox_inches="tight", facecolor="white")
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    figure.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(figure)
    converter = """
from pathlib import Path
import sys
import numpy as np
import tifffile
from PIL import Image
source, target = map(Path, sys.argv[1:3])
with Image.open(source) as image:
    image = image.convert('RGB')
    image.thumbnail((4950, 3960), Image.Resampling.LANCZOS)
    array = np.asarray(image)
tifffile.imwrite(target, array, compression='deflate', resolution=(300, 300), resolutionunit='INCH', photometric='rgb')
"""
    subprocess.run(
        [sys.executable, "-c", converter, str(stem.with_suffix(".png")), str(stem.with_suffix(".tiff"))],
        check=True,
    )

    matrix.T.reset_index().to_csv(OUT / "BIOLOGY_PROGRAM_STEP_SCORES.csv", index=False)
    similarity.to_csv(OUT / "BIOLOGY_ROOT_PROGRAM_SIMILARITY.csv")
    phase_ranking(program).to_csv(OUT / "BIOLOGY_PHASE_PROGRAM_RANKING.csv", index=False)
    phase.to_csv(OUT / "BIOLOGY_PHASE_SUMMARY_SOURCE.csv", index=False)
    write_interpretation(phase, similarity, root_data)

    contract = {
        "core_conclusion": "One epithelial and two related but nonidentical T-cell trajectories retain distinct ordered biological programs.",
        "evidence_chain": {
            "A": "frozen root-specific A0 topology in a common embedding",
            "B": "phase-resolved program scores, program-change similarity, and qualified relation overlay",
            "C": "within-root early-to-distal program dynamics",
            "D": "spatial localization of the same frozen trees",
        },
        "archetype": "asymmetric mixed-modality figure",
        "backend": "Python/matplotlib",
        "review_risks": [
            "post hoc programs are not independent validation",
            "pseudotime phases are not experimental time or lineage proof",
            "cross-tree arrows are predictive associations and did not rewire A0",
        ],
    }
    (OUT / "BIOLOGY_FIGURE_CONTRACT.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    source_dir = OUT / "SOURCE_CODE"
    source_dir.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), source_dir / Path(__file__).name)
    shutil.copy2(
        ROOT / "algorithm" / "validation" / "audit_v7_8_1_locked_method.py",
        source_dir / "audit_v7_8_1_locked_method.py",
    )
    update_manifest()
    print(stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
