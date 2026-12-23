# -*- coding: utf-8 -*-
from pathlib import Path

from PIL import Image, ImageChops
import matplotlib.pyplot as plt
import matplotlib as mpl


ROOT = Path(r"D:\桌面\NicheForest")

# ============================================================
# INPUTS
# ============================================================

SIM_DIR = ROOT / "outputs" / "sim_K2_sep_tree_process_panels"

SIM_PANELS = {
    "a": (
        SIM_DIR / "A_ground_truth_origins.png",
        "Ground-truth origins",
        0.08,
    ),
    "b": (
        SIM_DIR / "B_predicted_branches_roots.png",
        "Predicted branches and roots",
        0.08,
    ),
    "c": (
        SIM_DIR / "C_predicted_pseudotime.png",
        "Cell-level pseudotime",
        0.08,
    ),
    "d": (
        SIM_DIR / "D_directed_final_tree.png",
        "Directed trajectory tree",
        0.08,
    ),
    "e": (
        SIM_DIR / "E_true_vs_predicted_topology.png",
        "Ground-truth and predicted topology",
        0.10,
    ),
}


BENCH_DIR = (
    ROOT
    / "outputs"
    / "public_method_unified_benchmark"
    / "public_method_microfigures"
)

BENCH_PANELS = {
    "a": (
        BENCH_DIR / "public_02_unified_metric_heatmap.png",
        "Mean unified scores",
        0.08,
    ),
    "b": (
        BENCH_DIR / "public_05_dataset_composite_tile.png",
        "Composite scores across datasets",
        0.08,
    ),
    "c": (
        BENCH_DIR / "public_07_root_topology_scatter.png",
        "Root–topology balance",
        0.08,
    ),
}


OUT = ROOT / "outputs" / "paper_schemeA_figures"


# ============================================================
# STYLE
# ============================================================

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Arial",
            "Helvetica",
            "DejaVu Sans",
            "sans-serif",
        ],
        "font.size": 8,
        "axes.titlesize": 9,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 180,
        "savefig.dpi": 600,
    }
)


# ============================================================
# IMAGE HELPERS
# ============================================================

def trim_white(
    img: Image.Image,
    pad: int = 6,
    tol: int = 8,
) -> Image.Image:
    """Trim only external white margins."""
    img = img.convert("RGB")

    bg = Image.new(
        "RGB",
        img.size,
        (255, 255, 255),
    )

    diff = ImageChops.difference(
        img,
        bg,
    )

    bbox = diff.getbbox()

    if bbox is None:
        return img

    l, t, r, b = bbox

    l = max(0, l - pad)
    t = max(0, t - pad)
    r = min(img.width, r + pad)
    b = min(img.height, b + pad)

    return img.crop((l, t, r, b))


def load_clean_panel(
    path: Path,
    top_crop_frac: float,
) -> Image.Image:
    """
    Remove the old standalone-panel title from the source PNG,
    then trim only the remaining outer whitespace.
    """
    if not path.is_file():
        raise FileNotFoundError(path)

    img = Image.open(path).convert("RGB")

    # Remove old A/B/C... title band.
    crop_top = int(
        round(
            img.height
            * float(top_crop_frac)
        )
    )

    img = img.crop(
        (
            0,
            crop_top,
            img.width,
            img.height,
        )
    )

    return trim_white(
        img,
        pad=5,
    )


def add_image_panel(
    ax,
    img: Image.Image,
    label: str,
    title: str,
):
    ax.imshow(img)
    ax.axis("off")

    # New manuscript-level lowercase panel label.
    ax.text(
        0.00,
        1.035,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=11.5,
        fontweight="bold",
    )

    ax.text(
        0.055,
        1.035,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
    )


def save_all(
    fig,
    stem: str,
):
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    svg = OUT / f"{stem}.svg"

    fig.savefig(
        png,
        bbox_inches="tight",
        facecolor="white",
        dpi=600,
    )

    fig.savefig(
        pdf,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        svg,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print("[PNG]", png)
    print("[PDF]", pdf)
    print("[SVG]", svg)


# ============================================================
# FIGURE 1
# Synthetic validation
# ============================================================

def make_synthetic_figure():

    panels = {
        key: (
            load_clean_panel(
                path,
                crop,
            ),
            title,
        )
        for key, (
            path,
            title,
            crop,
        ) in SIM_PANELS.items()
    }

    fig = plt.figure(
        figsize=(7.35, 6.9),
        facecolor="white",
    )

    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[
            1.00,
            1.00,
            0.82,
        ],
        hspace=0.23,
        wspace=0.15,
        left=0.035,
        right=0.985,
        top=0.93,
        bottom=0.025,
    )

    # a / b
    ax = fig.add_subplot(
        gs[0, 0]
    )
    add_image_panel(
        ax,
        panels["a"][0],
        "a",
        panels["a"][1],
    )

    ax = fig.add_subplot(
        gs[0, 1]
    )
    add_image_panel(
        ax,
        panels["b"][0],
        "b",
        panels["b"][1],
    )

    # c / d
    ax = fig.add_subplot(
        gs[1, 0]
    )
    add_image_panel(
        ax,
        panels["c"][0],
        "c",
        panels["c"][1],
    )

    ax = fig.add_subplot(
        gs[1, 1]
    )
    add_image_panel(
        ax,
        panels["d"][0],
        "d",
        panels["d"][1],
    )

    # e spans bottom row
    ax = fig.add_subplot(
        gs[2, :]
    )
    add_image_panel(
        ax,
        panels["e"][0],
        "e",
        panels["e"][1],
    )

    fig.suptitle(
        "Synthetic validation of multiroot trajectory construction on sim_K2_sep",
        x=0.5,
        y=0.985,
        fontsize=11.5,
        fontweight="bold",
    )

    save_all(
        fig,
        "Figure_synthetic_multiroot_validation_schemeA",
    )


# ============================================================
# FIGURE 2
# Public-method benchmark
# ============================================================

def make_benchmark_figure():

    panels = {
        key: (
            load_clean_panel(
                path,
                crop,
            ),
            title,
        )
        for key, (
            path,
            title,
            crop,
        ) in BENCH_PANELS.items()
    }

    fig = plt.figure(
        figsize=(7.35, 5.75),
        facecolor="white",
    )

    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[
            1.00,
            1.03,
        ],
        width_ratios=[
            1.45,
            1.00,
        ],
        hspace=0.29,
        wspace=0.20,
        left=0.045,
        right=0.985,
        top=0.91,
        bottom=0.035,
    )

    # a spans top row
    ax = fig.add_subplot(
        gs[0, :]
    )
    add_image_panel(
        ax,
        panels["a"][0],
        "a",
        panels["a"][1],
    )

    # b
    ax = fig.add_subplot(
        gs[1, 0]
    )
    add_image_panel(
        ax,
        panels["b"][0],
        "b",
        panels["b"][1],
    )

    # c
    ax = fig.add_subplot(
        gs[1, 1]
    )
    add_image_panel(
        ax,
        panels["c"][0],
        "c",
        panels["c"][1],
    )

    fig.suptitle(
        "Unified benchmark of public trajectory-inference methods",
        x=0.5,
        y=0.98,
        fontsize=11.5,
        fontweight="bold",
    )

    save_all(
        fig,
        "Figure_public_method_benchmark_schemeA",
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "[RUN] Scheme-A synthetic + benchmark figures"
    )

    make_synthetic_figure()

    make_benchmark_figure()

    print(
        "[DONE] all Scheme-A figures generated"
    )


if __name__ == "__main__":
    main()