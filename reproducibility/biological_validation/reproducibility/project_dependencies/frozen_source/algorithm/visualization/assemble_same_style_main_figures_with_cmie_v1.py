#!/usr/bin/env python3
"""Preserve the three legacy main figures and append only frozen CMI-E evidence."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


BLUE = "#2F78BD"
GREEN = "#1D9266"
ORANGE = "#DE7C20"
PINK = "#C67FA2"
GRAY = "#88939D"
LIGHT = "#D7DEE5"
INK = "#222222"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    choices = [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\calibrib.ttf"] if bold else [
        r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\calibri.ttf"
    ]
    for path in choices:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.2,
            "axes.labelsize": 7.2,
            "axes.titlesize": 8.0,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.2,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def normalize_columns(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    result = []
    for column in columns:
        values = frame[column].to_numpy(float)
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
        result.append(np.zeros_like(values) if high <= low else (values - low) / (high - low))
    return np.column_stack(result)


def make_cmie_strip(audit_path: Path, output: Path, width_px: int = 4700) -> Path:
    frame = pd.read_csv(audit_path)
    frame["pair"] = frame.source_root.astype(str) + "→" + frame.receiver_root.astype(str)
    columns = [
        "raw_dependency",
        "environment_adjusted_dependency",
        "environment_drop",
        "environment_trust",
        "environment_conflict",
    ]
    short = ["raw dep.", "env.-adjusted", "env. drop", "env. trust", "env. conflict"]
    cmap = LinearSegmentedColormap.from_list("cmie", ["#FFFDE1", "#8DD3C7", "#3AAFB9", "#12366F"])

    dpi = 300
    fig = plt.figure(figsize=(width_px / dpi, 3.55), dpi=dpi, facecolor="white")
    grid = fig.add_gridspec(1, 4, width_ratios=[2.05, 1.05, 1.08, 1.15], wspace=0.48,
                            left=0.055, right=0.985, top=0.78, bottom=0.20)

    ax_a = fig.add_subplot(grid[0, 0])
    matrix = normalize_columns(frame, columns)
    image = ax_a.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    for row in range(len(frame)):
        raw = [frame.iloc[row][name] for name in columns]
        for col, value in enumerate(raw):
            label = f"{value:.1e}" if col in (0, 1, 4) else f"{value:.2f}"
            ax_a.text(col, row, label, ha="center", va="center", fontsize=5.7,
                      color="white" if matrix[row, col] > 0.62 else INK)
    ax_a.set_xticks(np.arange(5), short, rotation=25, ha="right")
    ax_a.set_yticks(np.arange(len(frame)), frame.pair)
    ax_a.tick_params(length=0)
    ax_a.set_title("a  Event-local CMI-E evidence channels", loc="left", pad=4)
    colorbar = fig.colorbar(image, ax=ax_a, fraction=0.025, pad=0.02)
    colorbar.set_label("channel-wise normalized")

    ax_b = fig.add_subplot(grid[0, 1])
    y = np.arange(len(frame))[::-1]
    ax_b.scatter(frame.scale065_primary_q, y, s=22, color=BLUE, label="scale 0.65", zorder=3)
    ax_b.scatter(frame.scale080_primary_q, y, s=24, facecolor="white", edgecolor=GREEN,
                 linewidth=1.0, label="scale 0.80", zorder=3)
    ax_b.axvline(0.15, color=ORANGE, linestyle="--", linewidth=0.9, label="q gate")
    ax_b.set_yticks(y, frame.pair)
    ax_b.set_xlim(0, 1.04)
    ax_b.set_xlabel("primary-channel q")
    ax_b.grid(axis="x", color="#E7EBEF", linewidth=0.55)
    ax_b.legend(loc="lower right")
    ax_b.set_title("b  Multiscale significance", loc="left", pad=4)

    ax_c = fig.add_subplot(grid[0, 2])
    loc = frame.multiscale_localized_branch_support_fraction.to_numpy(float)
    passed = frame.localization_support_pass.astype(bool).to_numpy()
    ax_c.barh(y, loc, color=np.where(passed, "#2A9AA2", GRAY), height=0.48)
    ax_c.axvline(0.15, color=ORANGE, linestyle="--", linewidth=0.9)
    ax_c.set_yticks(y, frame.pair)
    ax_c.set_xlim(0, max(0.22, float(loc.max()) + 0.03))
    ax_c.set_xlabel("localized branch support")
    ax_c.grid(axis="x", color="#E7EBEF", linewidth=0.55)
    ax_c.set_title("c  Event localization", loc="left", pad=4)

    ax_d = fig.add_subplot(grid[0, 3])
    labels = ["directed\npairs", "CMI-E\nchannels", "formal\ncalls", "topology\nchange"]
    values = [6, 5, int(frame.is_called.astype(bool).sum()), int(frame.refinement_eligible.astype(bool).sum())]
    colors = [BLUE, GRAY, ORANGE, GREEN]
    x = np.arange(4)
    ax_d.bar(x, values, color=colors, width=0.58)
    for xi, value in zip(x, values):
        ax_d.text(xi, value + 0.18, str(value), ha="center", va="bottom", fontsize=7.0)
    ax_d.set_xticks(x, labels)
    ax_d.set_ylim(0, 6.8)
    ax_d.set_ylabel("count")
    ax_d.grid(axis="y", color="#E7EBEF", linewidth=0.55)
    ax_d.set_title("d  Frozen breast outcome", loc="left", pad=4)

    fig.text(0.018, 0.925, "E", fontsize=10.5, fontweight="bold", va="top")
    fig.text(0.043, 0.925, "CMI-E evidence and conservative relation gate", fontsize=10.5,
             fontweight="bold", va="top")
    strip = output / "Figure2_CMI_E_appendix_strip.png"
    fig.savefig(strip, dpi=dpi, facecolor="white")
    plt.close(fig)
    return strip


def append_cmie(original: Path, strip: Path, output: Path) -> Path:
    base = Image.open(original).convert("RGB")
    panel = Image.open(strip).convert("RGB")
    if panel.width != base.width:
        panel = panel.resize((base.width, round(panel.height * base.width / panel.width)), Image.Resampling.LANCZOS)
    gap = 35
    canvas = Image.new("RGB", (base.width, base.height + gap + panel.height), "white")
    canvas.paste(base, (0, 0))
    canvas.paste(panel, (0, base.height + gap))
    target = output / "Figure2_revised_final_compact_with_CMI_E.png"
    canvas.save(target, dpi=(300, 300))
    canvas.save(output / "Figure2_revised_final_compact_with_CMI_E.pdf", "PDF", resolution=300)
    return target


def make_figure4(root: Path, output: Path) -> None:
    p4 = pd.read_csv(root / "outputs/NicheForest_paper_frozen_candidate/P4_root_conditioned_benchmark/P4_CORE_PAIRED_DELTA.csv")
    p8r = pd.read_csv(root / "outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation/P8_ROOT_IDENTITY_AUDIT.csv")
    p8b = pd.read_csv(root / "outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation/P8_BRANCH_IDENTITY_AUDIT.csv")
    p9 = pd.read_csv(root / "outputs/NicheForest_paper_frozen_candidate/P9_multitree_vs_singletree/P9_BIOLOGICAL_EFFECT_SIZES.csv")
    synth = pd.read_csv(root / "outputs/NicheForest_paper_frozen_candidate/FINAL_SYNTHETIC_BENCHMARK.csv")

    fig = plt.figure(figsize=(14.0, 8.5), dpi=300, facecolor="white")
    outer = fig.add_gridspec(2, 2, left=0.07, right=0.98, top=0.92, bottom=0.09, hspace=0.40, wspace=0.30)

    ax_a = fig.add_subplot(outer[0, 0])
    metrics = ["delta_branch_ARI_rootwise", "delta_topology_F1", "delta_pseudotime_spearman"]
    matrix = p4.set_index("dataset")[metrics].to_numpy(float)
    scale = float(np.max(np.abs(matrix)))
    im = ax_a.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-scale, vmax=scale)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax_a.text(j, i, f"{matrix[i, j]:+.2f}", ha="center", va="center", fontsize=6.2,
                      color="white" if abs(matrix[i, j]) > 0.65 * scale else INK)
    ax_a.set_xticks(range(3), ["Branch ARI", "Topology F1", "Pseudotime"], rotation=25, ha="right")
    ax_a.set_yticks(range(len(p4)), p4.dataset)
    ax_a.tick_params(length=0)
    fig.colorbar(im, ax=ax_a, fraction=0.035, pad=0.02, label="current T0 minus root-conditioned MSF")
    ax_a.set_title("a  Seven-dataset paired benchmark", loc="left", pad=5)

    right = outer[0, 1].subgridspec(1, 2, wspace=0.48)
    ax_b1 = fig.add_subplot(right[0, 0])
    values = p8r.standardized_centroid_distance.to_numpy(float)
    y = np.arange(len(p8r))[::-1]
    ax_b1.hlines(y, 0, values, color=LIGHT, linewidth=1.3)
    ax_b1.scatter(values, y, s=28, color=BLUE, zorder=3)
    ax_b1.axvline(0.5, color=LIGHT, linestyle="--", linewidth=0.9)
    ax_b1.set_yticks(y, p8r.root_a + " vs " + p8r.root_b)
    ax_b1.set_xlim(0, 1.0)
    ax_b1.set_xlabel("signature distance")
    ax_b1.grid(axis="x", color="#E7EBEF", linewidth=0.55)
    ax_b1.set_title("b  Root-conditioned profiles", loc="left", pad=5)

    ax_b2 = fig.add_subplot(right[0, 1])
    y2 = np.arange(len(p8b))[::-1]
    ax_b2.barh(y2, p8b.n_qualifying_specializations, color=[BLUE, BLUE, GREEN, GREEN, GREEN, ORANGE, ORANGE])
    ax_b2.set_yticks(y2, p8b.branch_id)
    ax_b2.set_xlim(0, 46)
    ax_b2.set_xlabel("qualifying scores (of 43)")
    ax_b2.grid(axis="x", color="#E7EBEF", linewidth=0.55)
    ax_b2.set_title("c  Branch specialization", loc="left", pad=5)

    ax_c = fig.add_subplot(outer[1, 0])
    effect = p9[p9.comparison.eq("multi_tree_minus_complexity_matched_global")].copy()
    labels = {"functional_continuity": "functional continuity", "program_separation": "program separation", "program_purity": "program purity"}
    y3 = np.arange(len(effect))[::-1]
    ax_c.axvline(0, color=INK, linewidth=0.8)
    for yi, row in zip(y3, effect.itertuples(index=False)):
        color = GREEN if row.point_delta > 0 else ORANGE
        ax_c.errorbar(row.point_delta, yi, xerr=[[row.point_delta - row.paired_ci_low], [row.paired_ci_high - row.point_delta]],
                      fmt="o", color=color, capsize=2.5, markersize=4.5, linewidth=1.0)
        ax_c.text(row.point_delta + (0.012 if row.point_delta > 0 else -0.012), yi, f"{row.point_delta:+.3f}",
                  ha="left" if row.point_delta > 0 else "right", va="center", fontsize=6.5)
    ax_c.set_yticks(y3, [labels[value] for value in effect.metric])
    ax_c.set_xlim(-0.12, 0.23)
    ax_c.set_xlabel("multi-tree minus complexity-matched single-tree")
    ax_c.grid(axis="x", color="#E7EBEF", linewidth=0.55)
    ax_c.set_title("d  Representation trade-off", loc="left", pad=5)

    lower = outer[1, 1].subgridspec(1, 2, wspace=0.42)
    ax_d1 = fig.add_subplot(lower[0, 0])
    ax_d1.bar(range(3), [0.692, 0.321, 1.0], color=[BLUE, ORANGE, GREEN], width=0.58)
    ax_d1.set_xticks(range(3), ["precision", "recall", "null safety"], rotation=18, ha="right")
    ax_d1.set_ylim(0, 1.12)
    ax_d1.set_ylabel("score")
    ax_d1.grid(axis="y", color="#E7EBEF", linewidth=0.55)
    ax_d1.set_title("e  Relation detector", loc="left", pad=5)

    ax_d2 = fig.add_subplot(lower[0, 1])
    gain = synth.inferred_topology_gain.to_numpy(float)
    counts = [int((gain < 0).sum()), int((gain == 0).sum()), int((gain > 0).sum())]
    ax_d2.bar(range(3), counts, color=[ORANGE, LIGHT, GREEN], width=0.58)
    for x, value in enumerate(counts):
        ax_d2.text(x, value + 0.6, str(value), ha="center", fontsize=6.5)
    ax_d2.set_xticks(range(3), ["negative", "zero", "positive"])
    ax_d2.set_ylim(0, max(counts) + 4)
    ax_d2.set_ylabel("held-out scenarios")
    ax_d2.text(0.98, 0.94, "oracle coarse gain: 0/30", transform=ax_d2.transAxes,
               ha="right", va="top", color=GRAY, fontsize=6.3)
    ax_d2.grid(axis="y", color="#E7EBEF", linewidth=0.55)
    ax_d2.set_title("f  Relation-conditioned topology gain", loc="left", pad=5)

    fig.text(0.025, 0.965, "A  Frozen trajectory benchmark", fontsize=10.2, fontweight="bold", va="top")
    fig.text(0.515, 0.965, "B  Breast biological validation", fontsize=10.2, fontweight="bold", va="top")
    fig.text(0.025, 0.485, "C  Matched single-tree control", fontsize=10.2, fontweight="bold", va="top")
    fig.text(0.515, 0.485, "D  Secondary relation and refinement evidence", fontsize=10.2, fontweight="bold", va="top")

    stem = output / "Figure4_additional_frozen_validation_same_style"
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    source = root / "outputs/CB_figure/paper_main_composites_revised"
    output = args.output or root / "outputs/CB_figure/paper_main_composites_same_style_final"
    output.mkdir(parents=True, exist_ok=True)
    setup_style()

    unchanged = [
        "Figure1_revised_vertical_trajectory_construction_and_benchmark.png",
        "Figure1_revised_vertical_trajectory_construction_and_benchmark.pdf",
        "Figure_synthetic_multiroot_validation_final.png",
    ]
    rows = []
    for name in unchanged:
        original = source / name
        target = output / name
        shutil.copy2(original, target)
        rows.append({"file": name, "source_sha256": sha256(original), "output_sha256": sha256(target),
                     "pixel_or_file_unchanged": sha256(original) == sha256(target)})

    cmie = root / "outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast/P6_RELATION_ABSTENTION_AUDIT.csv"
    strip = make_cmie_strip(cmie, output)
    figure2 = append_cmie(source / "Figure2_revised_final_compact.png", strip, output)
    original_pixels = np.asarray(Image.open(source / "Figure2_revised_final_compact.png").convert("RGB"))
    output_pixels = np.asarray(Image.open(figure2).convert("RGB"))[: original_pixels.shape[0], : original_pixels.shape[1]]
    rows.append({"file": figure2.name, "source_sha256": sha256(source / "Figure2_revised_final_compact.png"),
                 "output_sha256": sha256(figure2), "pixel_or_file_unchanged": bool(np.array_equal(original_pixels, output_pixels))})

    make_figure4(root, output)
    shutil.copy2(cmie, output / "SOURCE_DATA_Figure2_CMI_E.csv")
    for path in [
        root / "outputs/NicheForest_paper_frozen_candidate/P4_root_conditioned_benchmark/P4_CORE_PAIRED_DELTA.csv",
        root / "outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation/P8_ROOT_IDENTITY_AUDIT.csv",
        root / "outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation/P8_BRANCH_IDENTITY_AUDIT.csv",
        root / "outputs/NicheForest_paper_frozen_candidate/P9_multitree_vs_singletree/P9_BIOLOGICAL_EFFECT_SIZES.csv",
        root / "outputs/NicheForest_paper_frozen_candidate/FINAL_SYNTHETIC_BENCHMARK.csv",
    ]:
        shutil.copy2(path, output / f"SOURCE_DATA_Figure4_{path.name}")
    pd.DataFrame(rows).to_csv(output / "UNCHANGED_PANEL_AUDIT.csv", index=False)
    print(output)


if __name__ == "__main__":
    main()
