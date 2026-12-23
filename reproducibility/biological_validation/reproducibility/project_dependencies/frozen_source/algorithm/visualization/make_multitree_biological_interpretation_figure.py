from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap


ROOT = Path(__file__).resolve().parents[2]
P8 = ROOT / "outputs" / "NicheForest_paper_frozen_candidate" / "P8_breast_biological_validation"
P9 = ROOT / "outputs" / "NicheForest_paper_frozen_candidate" / "P9_clean_rerun"
OUT = ROOT / "outputs" / "CB_figure" / "paper_main_composites_legacy_style_current_frozen"

ROOT_COLORS = {"R0": "#c93442", "R1": "#1f69bd", "R2": "#16864b"}
ROOT_LIGHT = {"R0": "#f2b7bd", "R1": "#b7d0ec", "R2": "#b8dec9"}
BRANCH_ORDER = ["R0_b0", "R0_b1", "R1_b0", "R1_b1", "R1_b2", "R2_b0", "R2_b1"]


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 10,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "#242424",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def read_csv(name: str, stage: str = "P8") -> pd.DataFrame:
    base = P8 if stage == "P8" else P9
    path = base / name
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def pretty_score(score_id: str) -> str:
    text = str(score_id).split("::", 1)[-1]
    replacements = {
        "B_CELL": "B-cell signature",
        "T_CELL_CORE": "T-cell core",
        "NAIVE_MEMORY_T": "Naive/memory T",
        "CYTOTOXIC": "Cytotoxic program",
        "G2-M Checkpoint": "G2/M checkpoint",
        "UV Response Dn": "UV response down",
        "IL-6/JAK/STAT3 Signaling": "IL-6/JAK/STAT3",
        "mTORC1 Signaling": "mTORC1 signaling",
        "Estrogen Response Early": "Early estrogen response",
        "Androgen Response": "Androgen response",
    }
    return replacements.get(text, text)


def panel_title(ax: plt.Axes, letter: str, title: str) -> None:
    ax.text(
        0,
        1.10,
        f"{letter}  {title}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=12.5,
        fontweight="bold",
        color="#111111",
    )


def weighted_mean(group: pd.DataFrame) -> float:
    weight = group["membership"].to_numpy(float)
    value = group["score"].to_numpy(float)
    if np.sum(weight) <= 0:
        return float(np.mean(value))
    return float(np.average(value, weights=weight))


def build_source_data() -> dict[str, pd.DataFrame]:
    program = read_csv("P8_PROGRAM_TABLE.csv")
    audit = read_csv("P8_BRANCH_IDENTITY_AUDIT.csv")
    step = read_csv("P8_STEP_FUNCTIONAL_SCORES.csv")
    progression = read_csv("P8_CONTINUOUS_PSEUDOTIME_FUNCTIONS.csv")
    assignments = read_csv("P8_STEP_ASSIGNMENTS.csv")
    signatures = read_csv("P8_INDEPENDENT_SIGNATURE_SCORES.csv")
    composition = read_csv("P8_CELL_COMPOSITION.csv")
    leave_out = read_csv("P8_LEAVE_CONSTRUCTION_GENES_OUT.csv")
    root_audit = read_csv("P8_ROOT_IDENTITY_AUDIT.csv")
    p9_effects = read_csv("P9_BIOLOGICAL_EFFECT_SIZES.csv", "P9")

    program = program.merge(
        audit[["branch_id", "best_score_id", "best_effect", "n_qualifying_specializations"]],
        on="branch_id",
        how="left",
    )
    program["driver_label"] = program["best_score_id"].map(pretty_score)
    program["root_color"] = program["root_id"].map(ROOT_COLORS)

    eligible = progression[
        (progression["spatial_block_permutation_q"] <= 0.05)
        & (progression["sign_stability"] >= 0.8)
    ].copy()
    eligible["abs_rho"] = eligible["spearman_rho"].abs()
    selected = (
        eligible.sort_values(["branch_id", "abs_rho"], ascending=[True, False])
        .groupby("branch_id", as_index=False)
        .first()
    )
    selected["pathway_label"] = selected["score_id"].map(pretty_score)

    step_selected = step.merge(
        selected[["branch_id", "score_id", "spearman_rho", "pathway_label"]],
        on=["branch_id", "score_id"],
        how="inner",
    )
    step_selected["step_z"] = step_selected.groupby("branch_id")["mean_score"].transform(
        lambda x: (x - x.mean()) / (x.std(ddof=0) if x.std(ddof=0) > 0 else 1.0)
    )

    selected_scores = list(dict.fromkeys(program["best_score_id"].tolist() + selected["score_id"].tolist()))
    root_membership = (
        assignments.groupby(["root_id", "unit_id"], as_index=False)["membership"].max()
    )
    root_scores = root_membership.merge(
        signatures[signatures["score_id"].isin(selected_scores)][["unit_id", "score_id", "score"]],
        on="unit_id",
        how="inner",
    )
    root_profile = (
        root_scores.groupby(["root_id", "score_id"], as_index=False)
        .apply(lambda g: pd.Series({"weighted_mean": weighted_mean(g)}), include_groups=False)
        .reset_index(drop=True)
    )
    root_profile["profile_z"] = root_profile.groupby("score_id")["weighted_mean"].transform(
        lambda x: (x - x.mean()) / (x.std(ddof=0) if x.std(ddof=0) > 0 else 1.0)
    )
    root_profile["pathway_label"] = root_profile["score_id"].map(pretty_score)

    comp = composition[
        (composition["scope"] == "branch") & (composition["annotation_level"] == "cell_type_coarse")
    ].copy()
    cell_types = [
        "T_cell",
        "Tumor_Epithelial",
        "Myeloid",
        "Other",
        "Epithelial",
        "Fibroblast",
        "B_cell",
        "Stem_Progenitor",
    ]
    comp = comp[comp["cell_type"].isin(cell_types)].copy()
    comp["cell_label"] = comp["cell_type"].replace(
        {
            "T_cell": "T cell",
            "Tumor_Epithelial": "Tumor/epithelial",
            "Stem_Progenitor": "Stem/progenitor",
            "B_cell": "B cell",
        }
    )

    robustness = (
        leave_out.groupby("branch_id", as_index=False)
        .agg(
            qualifying_effects=("full_effect_qualifies", "sum"),
            effects_surviving=("sensitivity_survives", "sum"),
        )
    )
    robustness["survival_fraction"] = np.where(
        robustness["qualifying_effects"] > 0,
        robustness["effects_surviving"] / robustness["qualifying_effects"],
        np.nan,
    )

    p9_matched = p9_effects[
        p9_effects["comparison"] == "multi_tree_minus_complexity_matched_global"
    ].copy()
    p9_matched["metric_label"] = p9_matched["metric"].replace(
        {
            "functional_continuity": "Functional continuity",
            "program_separation": "Program separation",
            "program_purity": "Program purity",
        }
    )

    return {
        "program": program,
        "root_profile": root_profile,
        "step_progression": step_selected,
        "composition": comp,
        "robustness": robustness,
        "root_audit": root_audit,
        "p9_matched": p9_matched,
    }


def draw_program_architecture(ax: plt.Axes, program: pd.DataFrame) -> None:
    ax.set_xlim(0, 6.6)
    ax.set_ylim(-0.05, 5.55)
    ax.axis("off")
    y_positions = {
        "R0_b0": 4.85,
        "R0_b1": 4.10,
        "R1_b0": 3.15,
        "R1_b1": 2.40,
        "R1_b2": 1.65,
        "R2_b0": 0.70,
        "R2_b1": 0.05,
    }
    root_y = {"R0": 4.48, "R1": 2.40, "R2": 0.38}

    for root, y0 in root_y.items():
        color = ROOT_COLORS[root]
        branches = program[program["root_id"] == root]
        ys = [y_positions[b] for b in branches["branch_id"]]
        ax.scatter([0.35], [y0], marker="*", s=260, c=color, edgecolor="#222222", linewidth=1.0, zorder=5)
        ax.text(0.05, y0, root, color=color, fontsize=10, fontweight="bold", ha="right", va="center")
        ax.plot([0.47, 1.00], [y0, y0], color=color, lw=2.6, solid_capstyle="round")
        for y in ys:
            ax.plot([1.00, 1.38], [y0, y], color=color, lw=1.7, alpha=0.9)

    for _, row in program.iterrows():
        branch = row["branch_id"]
        root = row["root_id"]
        y = y_positions[branch]
        n_steps = int(row["n_frozen_states"])
        color = ROOT_COLORS[root]
        light = ROOT_LIGHT[root]
        xs = np.linspace(1.45, 3.35, n_steps)
        cmap = LinearSegmentedColormap.from_list(f"{branch}_cmap", [color, light])
        ax.plot(xs, np.full_like(xs, y), color=color, lw=2.1, alpha=0.9)
        for idx, x in enumerate(xs):
            ax.scatter(
                x,
                y,
                s=72,
                c=[cmap(idx / max(n_steps - 1, 1))],
                edgecolor="white",
                linewidth=0.7,
                zorder=4,
            )
            ax.text(x, y - 0.25, str(idx + 1), ha="center", va="top", fontsize=6.5, color="#555555")
        ax.text(1.43, y + 0.23, branch.replace("_", "-"), color=color, fontsize=7.2, fontweight="bold")
        driver = row["driver_label"]
        direction = "+" if float(row["best_effect"]) > 0 else "−"
        ax.text(
            3.62,
            y,
            f"{driver}  {direction}{abs(float(row['best_effect'])):.2f}",
            ha="left",
            va="center",
            fontsize=7.6,
            color="#222222",
        )
        ax.text(6.48, y, f"n={int(row['n_unique_metacells'])}", ha="right", va="center", fontsize=6.7, color="#777777")

    ax.text(1.45, 5.33, "early", ha="center", va="bottom", fontsize=7, color="#777777")
    ax.text(3.35, 5.33, "late", ha="center", va="bottom", fontsize=7, color="#777777")
    ax.text(3.62, 5.33, "strongest audited branch driver", ha="left", va="bottom", fontsize=7, color="#777777")
    ax.text(
        0.02,
        -0.13,
        "3 root-conditioned trees   ·   7 branch programs   ·   25 frozen functional steps",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
        color="#6f7b87",
    )


def draw_root_profile(ax: plt.Axes, profile: pd.DataFrame, program: pd.DataFrame) -> None:
    priority = list(dict.fromkeys(program["best_score_id"].tolist()))
    extra = [
        "Hallmark_2020::IL-6/JAK/STAT3 Signaling",
        "Hallmark_2020::mTORC1 Signaling",
        "Hallmark_2020::Estrogen Response Early",
        "external_curated::NAIVE_MEMORY_T",
    ]
    score_order = list(dict.fromkeys(priority + extra))[:9]
    matrix = (
        profile[profile["score_id"].isin(score_order)]
        .pivot(index="score_id", columns="root_id", values="profile_z")
        .reindex(index=score_order, columns=["R0", "R1", "R2"])
    )
    matrix.index = [pretty_score(x) for x in matrix.index]
    cmap = sns.diverging_palette(238, 12, s=78, l=52, as_cmap=True)
    sns.heatmap(
        matrix,
        ax=ax,
        cmap=cmap,
        center=0,
        vmin=-1.5,
        vmax=1.5,
        annot=True,
        fmt=".1f",
        annot_kws={"fontsize": 6.6},
        linewidths=0.7,
        linecolor="white",
        cbar_kws={"label": "root-profile z score", "shrink": 0.72, "pad": 0.03},
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", length=0, labelrotation=0)
    ax.tick_params(axis="y", length=0, labelrotation=0)
    for label in ax.get_xticklabels():
        label.set_fontweight("bold")
        label.set_color(ROOT_COLORS[label.get_text()])
    ax.text(
        0,
        -0.13,
        "Post-freeze signatures; exact branch-construction HVGs removed",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color="#6f7b87",
    )


def draw_step_progression(ax: plt.Axes, data: pd.DataFrame) -> None:
    rows = []
    for idx, branch in enumerate(BRANCH_ORDER):
        sub = data[data["branch_id"] == branch].sort_values("step_order")
        if sub.empty:
            continue
        root = branch.split("_")[0]
        y = len(BRANCH_ORDER) - 1 - idx
        pathway = sub["pathway_label"].iloc[0]
        rho = float(sub["spearman_rho"].iloc[0])
        rows.append((y, branch, root, pathway, rho, sub))

    norm = mpl.colors.Normalize(vmin=-1.7, vmax=1.7)
    cmap = sns.diverging_palette(238, 12, s=78, l=52, as_cmap=True)
    for y, branch, root, pathway, rho, sub in rows:
        ax.axhspan(y - 0.44, y + 0.44, color=ROOT_LIGHT[root], alpha=0.22, zorder=0)
        x = sub["step_order"].to_numpy(float)
        z = sub["step_z"].to_numpy(float)
        sizes = 28 + 1.8 * np.sqrt(sub["n"].to_numpy(float))
        ax.plot(x, np.full_like(x, y), color="#a9b1b8", lw=1.5, zorder=1)
        ax.scatter(x, np.full_like(x, y), c=z, cmap=cmap, norm=norm, s=sizes, edgecolor="white", lw=0.8, zorder=3)
        ax.text(4.18, y, f"ρ={rho:+.2f}", va="center", ha="left", fontsize=7, color=ROOT_COLORS[root], fontweight="bold")

    labels = [f"{b.replace('_', '-')}  |  {data[data['branch_id'] == b]['pathway_label'].iloc[0]}" for b in BRANCH_ORDER]
    ax.set_yticks(range(len(BRANCH_ORDER)))
    ax.set_yticklabels(labels[::-1])
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlim(0.72, 4.55)
    ax.set_xlabel("Frozen step order  (early → late)")
    ax.set_ylabel("")
    ax.grid(axis="x", color="#e5e9ed", lw=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = plt.colorbar(sm, ax=ax, fraction=0.018, pad=0.025)
    cbar.set_label("within-program step z score")
    cbar.ax.tick_params(labelsize=6.5)


def draw_composition(ax: plt.Axes, comp: pd.DataFrame) -> None:
    cell_order = ["T cell", "Tumor/epithelial", "Myeloid", "Other", "Epithelial", "Fibroblast", "B cell", "Stem/progenitor"]
    matrix = (
        comp.pivot(index="branch_id", columns="cell_label", values="fraction")
        .reindex(index=BRANCH_ORDER, columns=cell_order)
        .fillna(0)
    )
    sns.heatmap(
        matrix,
        ax=ax,
        cmap=sns.light_palette("#276aa3", as_cmap=True),
        vmin=0,
        vmax=0.6,
        annot=matrix.map(lambda x: f"{x:.0%}" if x >= 0.08 else ""),
        fmt="",
        annot_kws={"fontsize": 6.1},
        linewidths=0.65,
        linecolor="white",
        cbar_kws={"label": "cell fraction", "shrink": 0.72, "pad": 0.02},
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", length=0, labelrotation=37)
    ax.tick_params(axis="y", length=0, labelrotation=0)
    for label in ax.get_xticklabels():
        label.set_fontsize(6.7)
    for label in ax.get_yticklabels():
        label.set_color(ROOT_COLORS[label.get_text().split("_")[0]])
        label.set_fontweight("bold")


def draw_robustness(ax: plt.Axes, robust: pd.DataFrame) -> None:
    robust = robust.set_index("branch_id").reindex(BRANCH_ORDER).reset_index()
    y = np.arange(len(robust))[::-1]
    for yi, row in zip(y, robust.itertuples()):
        root = row.branch_id.split("_")[0]
        value = float(row.survival_fraction)
        ax.plot([0, value], [yi, yi], color=ROOT_LIGHT[root], lw=6, solid_capstyle="round")
        ax.scatter(value, yi, s=45, color=ROOT_COLORS[root], edgecolor="white", lw=0.8, zorder=3)
        ax.text(1.02, yi, f"{int(row.effects_surviving)}/{int(row.qualifying_effects)}", va="center", fontsize=6.8, color="#555555")
    ax.axvline(0.70, color="#d58d28", ls="--", lw=1.2)
    ax.set_xlim(0, 1.17)
    ax.set_yticks(y)
    ax.set_yticklabels([b.replace("_", "-") for b in BRANCH_ORDER])
    ax.set_xlabel("Effects retained after construction-HVG removal")
    ax.set_xticks([0, 0.5, 0.7, 1.0])
    ax.set_xticklabels(["0", "50%", "70%", "100%"])
    ax.grid(axis="x", color="#e5e9ed", lw=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    total_survive = int(robust["effects_surviving"].sum())
    total_qualify = int(robust["qualifying_effects"].sum())
    ax.text(0.99, 1.03, f"overall {total_survive}/{total_qualify} = {total_survive/total_qualify:.1%}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.3, fontweight="bold")


def draw_matched_control(ax: plt.Axes, effects: pd.DataFrame) -> None:
    order = ["functional_continuity", "program_separation", "program_purity"]
    effects = effects.set_index("metric").reindex(order).reset_index()
    y = np.arange(len(effects))[::-1]
    for yi, row in zip(y, effects.itertuples()):
        point = float(row.point_delta)
        low = float(row.paired_ci_low)
        high = float(row.paired_ci_high)
        color = "#16864b" if bool(row.direction_favors_multi_tree) else "#d97a1f"
        ax.plot([low, high], [yi, yi], color=color, lw=2.2, solid_capstyle="round")
        ax.scatter(point, yi, marker="D", s=55, color=color, edgecolor="white", lw=0.8, zorder=3)
        ax.text(high + 0.008, yi, f"{point:+.3f}", va="center", ha="left", fontsize=6.8, color="#444444")
        ax.text(-0.107, yi + 0.22, row.metric_label, va="bottom", ha="left", fontsize=7.1, color="#222222")
    ax.axvline(0, color="#232323", lw=1.0)
    ax.set_yticks([])
    ax.set_xlim(-0.11, 0.22)
    ax.set_ylim(-0.35, 2.48)
    ax.set_xlabel("Multi-tree − complexity-matched single tree")
    ax.grid(axis="x", color="#e5e9ed", lw=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.text(0.02, 1.03, "single tree", transform=ax.transAxes, ha="left", va="bottom", fontsize=6.8, color="#d97a1f")
    ax.text(0.98, 1.03, "multi-tree", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8, color="#16864b")


def save_source_data(data: dict[str, pd.DataFrame]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mapping = {
        "program": "Figure_biology_source_program_architecture.csv",
        "root_profile": "Figure_biology_source_root_profiles.csv",
        "step_progression": "Figure_biology_source_step_progression.csv",
        "composition": "Figure_biology_source_branch_cell_composition.csv",
        "robustness": "Figure_biology_source_leave_construction_genes_out.csv",
        "root_audit": "Figure_biology_source_root_identity_audit.csv",
        "p9_matched": "Figure_biology_source_matched_single_tree_effects.csv",
    }
    for key, filename in mapping.items():
        data[key].to_csv(OUT / filename, index=False)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_figure(data: dict[str, pd.DataFrame]) -> list[Path]:
    set_style()
    fig = plt.figure(figsize=(18, 12.2))
    grid = fig.add_gridspec(
        3,
        12,
        height_ratios=[1.12, 1.03, 0.95],
        left=0.100,
        right=0.982,
        top=0.955,
        bottom=0.105,
        hspace=0.47,
        wspace=1.0,
    )
    ax_a = fig.add_subplot(grid[0, :7])
    ax_b = fig.add_subplot(grid[0, 7:])
    ax_c = fig.add_subplot(grid[1, :])
    ax_d = fig.add_subplot(grid[2, :5])
    ax_e = fig.add_subplot(grid[2, 5:8])
    ax_f = fig.add_subplot(grid[2, 8:])

    panel_title(ax_a, "A", "Frozen multi-tree program architecture")
    draw_program_architecture(ax_a, data["program"])
    panel_title(ax_b, "B", "Root-level functional profiles")
    draw_root_profile(ax_b, data["root_profile"], data["program"])
    panel_title(ax_c, "C", "Ordered functional changes across frozen branch steps")
    draw_step_progression(ax_c, data["step_progression"])
    panel_title(ax_d, "D", "Cells mapped to branch programs")
    draw_composition(ax_d, data["composition"])
    panel_title(ax_e, "E", "Leave-construction-genes-out robustness")
    draw_robustness(ax_e, data["robustness"])
    panel_title(ax_f, "F", "Multi-tree versus matched single-tree control")
    draw_matched_control(ax_f, data["p9_matched"])

    fig.text(
        0.100,
        0.020,
        "Frozen breast T0; branch and step assignments were fixed before enrichment. P9 matched-control evidence supports program separation and purity, not improved functional continuity.",
        ha="left",
        va="bottom",
        fontsize=7.3,
        color="#6f7b87",
    )

    stem = OUT / "Figure_biological_interpretation_multitree_final"
    outputs = [stem.with_suffix(".png"), stem.with_suffix(".pdf"), stem.with_suffix(".svg")]
    fig.savefig(outputs[0], dpi=320)
    fig.savefig(outputs[1])
    fig.savefig(outputs[2])
    plt.close(fig)
    return outputs


def configure_paths(package_root: Path | None, output: Path | None) -> None:
    global ROOT, P8, P9, OUT
    if package_root is not None:
        ROOT = package_root.expanduser().resolve()
        result_root = ROOT / "results" / "NicheForest_paper_frozen_candidate"
        P8 = result_root / "P8_breast_biological_validation"
        P9 = result_root / "P9_clean_rerun"
        OUT = (output or ROOT / "figures" / "current_frozen_rewrite").expanduser().resolve()
    elif output is not None:
        OUT = output.expanduser().resolve()
    OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the frozen multi-tree biological interpretation figure.")
    parser.add_argument("--package-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    configure_paths(args.package_root, args.output)

    data = build_source_data()
    save_source_data(data)
    outputs = make_figure(data)
    manifest = {
        "figure": "Figure_biological_interpretation_multitree_final",
        "primary_object": "frozen breast branch-scale T0",
        "conclusion": "Multi-tree decomposition resolves distinct, purer parallel functional programs; matched-control functional continuity is not improved.",
        "claim_limits": [
            "Branch driver labels are statistical audit labels, not lineage names.",
            "Trees and steps were frozen before functional scoring.",
            "Exact branch-construction HVGs were removed from primary biological scores.",
            "The same expression panel contributed to PCA geometry, so this is not an independent assay validation.",
        ],
        "inputs": {},
        "outputs": {},
    }
    input_paths = [
        P8 / "P8_PROGRAM_TABLE.csv",
        P8 / "P8_BRANCH_IDENTITY_AUDIT.csv",
        P8 / "P8_STEP_FUNCTIONAL_SCORES.csv",
        P8 / "P8_CONTINUOUS_PSEUDOTIME_FUNCTIONS.csv",
        P8 / "P8_STEP_ASSIGNMENTS.csv",
        P8 / "P8_INDEPENDENT_SIGNATURE_SCORES.csv",
        P8 / "P8_CELL_COMPOSITION.csv",
        P8 / "P8_LEAVE_CONSTRUCTION_GENES_OUT.csv",
        P8 / "P8_ROOT_IDENTITY_AUDIT.csv",
        P9 / "P9_BIOLOGICAL_EFFECT_SIZES.csv",
    ]
    for path in input_paths:
        manifest["inputs"][str(path.relative_to(ROOT))] = sha256(path)
    for path in outputs:
        manifest["outputs"][str(path.relative_to(ROOT))] = sha256(path)
    manifest_path = OUT / "Figure_biological_interpretation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=True), encoding="utf-8")
    print(json.dumps({"outputs": [str(p) for p in outputs], "manifest": str(manifest_path)}, indent=2))


if __name__ == "__main__":
    main()
