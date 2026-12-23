# -*- coding: utf-8 -*-
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageChops


ROOT = Path(r"D:\桌面\NicheForest")


# ============================================================
# INPUTS
# ============================================================

# ---------- Figure 1A ----------
CLUSTER = (
    ROOT
    / "outputs"
    / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
    / "01_all_datasets_graph_constrained_clusters_auto_k_detailed"
    / "xenium_breast"
    / "stages"
    / "02A_current_formal_clusters_three_panel_lowercase_nofooter.png"
)

# ---------- Figure 1B ----------
# This is the clean direction panel used as B in the previous
# refinement-direction AB composite.
DIRECTION_CANDIDATES = [
    (
        ROOT
        / "outputs"
        / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
        / "06_final_exact_anchor_direction_v3"
        / "xenium_breast"
        / "xenium_breast_exact_anchor_direction_overview_clean_v4.png"
    ),
    (
        ROOT
        / "outputs"
        / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
        / "06_final_exact_anchor_direction_v3"
        / "xenium_breast"
        / "xenium_breast_exact_anchor_direction_overview_v3.png"
    ),
]

# ---------- Figure 1C ----------
BENCH_HEATMAP = (
    ROOT
    / "outputs"
    / "public_method_unified_benchmark"
    / "public_method_microfigures"
    / "public_02_unified_metric_heatmap.png"
)


# ---------- Figure 2A ----------
CANDIDATE = (
    ROOT
    / "outputs"
    / "CB_figure"
    / "candidate_graph_publish_style_v15_nicheforest_v15_lowercase_nofooter_fixed"
    / "xenium_breast"
    / "candidate_graph_overview.png"
)

# ---------- Figure 2B ----------
SOFT = (
    ROOT
    / "outputs"
    / "CB_figure"
    / "soft_assignment_v3_lowercase"
    / "xenium_breast"
    / "soft_assignment_overview_v3.png"
)

# ---------- Figure 2C ----------
RELATION = (
    ROOT
    / "outputs"
    / "CB_figure_v7_8_1_FROZEN_legacy_style_rebuild"
    / "04_tree_tree_interaction_v12_refined"
    / "xenium_breast"
    / "tree_tree_interaction_event_overview_v12.png"
)

# ---------- Figure 2D ----------
REFINEMENT = (
    ROOT
    / "outputs"
    / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
    / "05_tree_refinement_before_after_v6_2"
    / "xenium_breast"
    / "xenium_breast_tree_refinement_before_after_combined_direct_v1.png"
)


OUT = (
    ROOT
    / "outputs"
    / "CB_figure"
    / "paper_main_composites_revised"
)

OUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# STYLE
# ============================================================

def load_font(size, bold=False):
    candidates = (
        [
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\calibrib.ttf",
            "DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\calibri.ttf",
            "DejaVuSans.ttf",
        ]
    )

    for fp in candidates:
        try:
            return ImageFont.truetype(str(fp), size=size)
        except Exception:
            pass

    return ImageFont.load_default()


FONT_FIG = load_font(42, True)
FONT_OUTER = load_font(31, True)
FONT_INNER = load_font(24, True)


# ============================================================
# HELPERS
# ============================================================

def must_exist(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing input image:\n{path}")
    return path


def first_existing(paths):
    for p in paths:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "None of the expected direction figures exists:\n"
        + "\n".join(map(str, paths))
    )


def open_rgb(path: Path):
    return Image.open(must_exist(path)).convert("RGB")


def trim_white(img, pad=6):
    img = img.convert("RGB")
    bg = Image.new("RGB", img.size, "white")
    diff = ImageChops.difference(img, bg)
    bbox = diff.getbbox()

    if bbox is None:
        return img

    l, t, r, b = bbox

    return img.crop(
        (
            max(0, l - pad),
            max(0, t - pad),
            min(img.width, r + pad),
            min(img.height, b + pad),
        )
    )


def fit(img, max_w, max_h):
    scale = min(
        max_w / img.width,
        max_h / img.height,
    )

    w = max(1, int(round(img.width * scale)))
    h = max(1, int(round(img.height * scale)))

    return img.resize(
        (w, h),
        Image.Resampling.LANCZOS,
    )


def crop_frac(img, left, top, right, bottom):
    w, h = img.size

    return img.crop(
        (
            int(round(left * w)),
            int(round(top * h)),
            int(round(right * w)),
            int(round(bottom * h)),
        )
    )


def erase_top_title(img, frac=0.075):
    """
    Erase only the source panel-title band.
    Useful when we need to assign new a/b/c titles.
    """
    img = img.copy()

    draw = ImageDraw.Draw(img)

    draw.rectangle(
        (
            0,
            0,
            img.width,
            int(round(img.height * frac)),
        ),
        fill="white",
    )

    return img


def add_inner_title(img, label, title):
    """
    Add a manuscript-style lowercase internal title.
    """
    header = 52

    out = Image.new(
        "RGB",
        (
            img.width,
            img.height + header,
        ),
        "white",
    )

    out.paste(
        img,
        (0, header),
    )

    draw = ImageDraw.Draw(out)

    draw.text(
        (4, 7),
        f"{label}  {title}",
        fill="black",
        font=FONT_INNER,
    )

    return out


def add_outer_header(canvas, x, y, label, title):
    draw = ImageDraw.Draw(canvas)

    draw.text(
        (x, y),
        label,
        fill="black",
        font=FONT_OUTER,
    )

    bbox = draw.textbbox(
        (0, 0),
        label,
        font=FONT_OUTER,
    )

    label_w = bbox[2] - bbox[0]

    draw.text(
        (
            x + label_w + 16,
            y,
        ),
        title,
        fill="black",
        font=FONT_OUTER,
    )


def centered_title(canvas, text, y):
    draw = ImageDraw.Draw(canvas)

    bbox = draw.textbbox(
        (0, 0),
        text,
        font=FONT_FIG,
    )

    w = bbox[2] - bbox[0]

    draw.text(
        (
            (canvas.width - w) // 2,
            y,
        ),
        text,
        fill="black",
        font=FONT_FIG,
    )


def save_png_pdf(canvas, stem):
    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"

    canvas.save(
        png,
        dpi=(300, 300),
    )

    canvas.save(
        pdf,
        "PDF",
        resolution=300,
    )

    print("[DONE]", png)
    print("[DONE]", pdf)


# ============================================================
# Figure 2A:
# Candidate graph -> ONLY R0/R1/R2 UMAP trajectories
# ============================================================

def build_candidate_three_trajectories():

    src = open_rgb(CANDIDATE)

    # Source layout:
    #
    #   spatial     R0
    #   R1          R2
    #
    # We only retain:
    #   R0  R1  R2
    #
    # Slight overlap avoids accidentally cutting axes.
    r0 = crop_frac(
        src,
        0.515,
        0.000,
        1.000,
        0.510,
    )

    r1 = crop_frac(
        src,
        0.000,
        0.485,
        0.500,
        1.000,
    )

    r2 = crop_frac(
        src,
        0.515,
        0.485,
        1.000,
        1.000,
    )

    panels = []

    for label, title, panel in [
        ("a", "Root-specific trajectory R0", r0),
        ("b", "Root-specific trajectory R1", r1),
        ("c", "Root-specific trajectory R2", r2),
    ]:

        panel = erase_top_title(
            panel,
            frac=0.070,
        )

        panel = trim_white(
            panel,
            pad=4,
        )

        panel = add_inner_title(
            panel,
            label,
            title,
        )

        panels.append(panel)

    target_h = 760
    gap = 35

    resized = []

    for panel in panels:

        scale = target_h / panel.height

        resized.append(
            panel.resize(
                (
                    int(panel.width * scale),
                    target_h,
                ),
                Image.Resampling.LANCZOS,
            )
        )

    total_w = (
        sum(p.width for p in resized)
        + gap * 2
    )

    out = Image.new(
        "RGB",
        (
            total_w,
            target_h,
        ),
        "white",
    )

    x = 0

    for panel in resized:

        out.paste(
            panel,
            (x, 0),
        )

        x += (
            panel.width
            + gap
        )

    return trim_white(
        out,
        pad=8,
    )


# ============================================================
# Figure 2B:
# Soft assignment WITHOUT bottom heatmap
# ============================================================

def build_soft_without_heatmap():

    src = open_rgb(SOFT)

    # Current layout:
    #
    # a b c
    # d e f
    # g heatmap
    #
    # Keep only first two rows.
    #
    # 0.745 is deliberately slightly conservative so the second
    # row colourbars remain intact.

    out = crop_frac(
        src,
        0.000,
        0.000,
        1.000,
        0.745,
    )

    return trim_white(
        out,
        pad=6,
    )


# ============================================================
# Figure 2D:
# first row a-d of tree refinement
# ============================================================

def build_refinement_first_row():

    src = open_rgb(REFINEMENT)

    # Direct 4x4 source:
    # first quarter ≈ overview a-d.
    #
    # Small safety margin at bottom preserves x-axis labels.

    out = crop_frac(
        src,
        0.000,
        0.000,
        1.000,
        0.268,
    )

    return trim_white(
        out,
        pad=6,
    )


# ============================================================
# FIGURE 1
#
# Vertical manuscript layout:
#
# A  Graph-constrained metacell states
#
# B  Final directed trajectories
#
# C  Public-method benchmark
#       a Mean unified scores
#       b Composite scores across datasets
#       c Root-topology balance
#
# ============================================================


def build_benchmark_three_panel():
    """
    Rebuild Figure 1C directly from the three public-method
    microfigures.

    Internal structure:
        a Mean unified scores
        b Composite scores across datasets
        c Root-topology balance

    The three panels are arranged horizontally.
    """

    bench_dir = (
        ROOT
        / "outputs"
        / "public_method_unified_benchmark"
        / "public_method_microfigures"
    )

    paths = [
        (
            "a",
            bench_dir
            / "public_02_unified_metric_heatmap.png",
        ),
        (
            "b",
            bench_dir
            / "public_05_dataset_composite_tile.png",
        ),
        (
            "c",
            bench_dir
            / "public_07_root_topology_scatter.png",
        ),
    ]

    loaded = []

    for label, path in paths:

        panel = trim_white(
            open_rgb(path),
            pad=5,
        )

        loaded.append(
            (
                label,
                panel,
            )
        )

    # Keep all three visually comparable.
    TARGET_H = 760
    GAP = 55
    LABEL_H = 48

    resized = []

    for label, panel in loaded:

        # Reserve a clean band above the original microfigure
        # only for the lowercase manuscript subpanel label.
        usable_h = TARGET_H - LABEL_H

        scale = min(
            usable_h / panel.height,
            1350 / panel.width,
        )

        new_w = int(
            round(
                panel.width * scale
            )
        )

        new_h = int(
            round(
                panel.height * scale
            )
        )

        panel = panel.resize(
            (
                new_w,
                new_h,
            ),
            Image.Resampling.LANCZOS,
        )

        block = Image.new(
            "RGB",
            (
                new_w,
                TARGET_H,
            ),
            "white",
        )

        block.paste(
            panel,
            (
                0,
                LABEL_H,
            ),
        )

        draw = ImageDraw.Draw(
            block
        )

        draw.text(
            (
                4,
                5,
            ),
            label,
            fill="black",
            font=FONT_INNER,
        )

        resized.append(
            block
        )

    total_w = (
        sum(
            panel.width
            for panel in resized
        )
        + GAP
        * (
            len(resized)
            - 1
        )
    )

    out = Image.new(
        "RGB",
        (
            total_w,
            TARGET_H,
        ),
        "white",
    )

    x = 0

    for panel in resized:

        out.paste(
            panel,
            (
                x,
                0,
            ),
        )

        x += (
            panel.width
            + GAP
        )

    return trim_white(
        out,
        pad=8,
    )




def build_direction_compact_figure1(direction_path):
    """
    Compact Figure 1B.

    The original direction overview is very wide because the three
    root colour bars span almost the full figure width.  Here the
    spatial panel, UMAP panel and colour-bar strip are separated and
    recombined into a tighter manuscript panel.
    """

    src = open_rgb(direction_path)

    w, h = src.size

    # --------------------------------------------------------
    # Separate the main plots from the bottom root colour bars.
    # --------------------------------------------------------

    body = src.crop(
        (
            0,
            0,
            w,
            int(round(h * 0.815)),
        )
    )

    bars = src.crop(
        (
            int(round(w * 0.075)),
            int(round(h * 0.790)),
            int(round(w * 0.925)),
            h,
        )
    )

    # --------------------------------------------------------
    # The clean direction overview has two equal-width panels:
    #
    #   spatial | UMAP
    #
    # Crop them separately so the long colour bars no longer
    # determine the horizontal bounding box.
    # --------------------------------------------------------

    bw, bh = body.size

    spatial = body.crop(
        (
            0,
            0,
            int(round(bw * 0.505)),
            bh,
        )
    )

    umap = body.crop(
        (
            int(round(bw * 0.495)),
            0,
            bw,
            bh,
        )
    )

    spatial = trim_white(
        spatial,
        pad=6,
    )

    umap = trim_white(
        umap,
        pad=6,
    )

    bars = trim_white(
        bars,
        pad=4,
    )

    # --------------------------------------------------------
    # Resize spatial / UMAP to equal displayed height.
    # --------------------------------------------------------

    TARGET_PANEL_H = 900

    def resize_h(img, target_h):

        scale = (
            target_h
            / img.height
        )

        return img.resize(
            (
                int(
                    round(
                        img.width
                        * scale
                    )
                ),
                target_h,
            ),
            Image.Resampling.LANCZOS,
        )

    spatial = resize_h(
        spatial,
        TARGET_PANEL_H,
    )

    umap = resize_h(
        umap,
        TARGET_PANEL_H,
    )

    # Slightly favour the spatial panel because it contains
    # denser spatial information.
    spatial = spatial.resize(
        (
            int(
                round(
                    spatial.width
                    * 1.08
                )
            ),
            spatial.height,
        ),
        Image.Resampling.LANCZOS,
    )

    PANEL_GAP = 45

    row_w = (
        spatial.width
        + PANEL_GAP
        + umap.width
    )

    row_h = max(
        spatial.height,
        umap.height,
    )

    row = Image.new(
        "RGB",
        (
            row_w,
            row_h,
        ),
        "white",
    )

    row.paste(
        spatial,
        (
            0,
            (
                row_h
                - spatial.height
            )
            // 2,
        ),
    )

    row.paste(
        umap,
        (
            spatial.width
            + PANEL_GAP,
            (
                row_h
                - umap.height
            )
            // 2,
        ),
    )

    # --------------------------------------------------------
    # Shorten the visual width of the root-colour-bar strip.
    # --------------------------------------------------------

    max_bar_w = int(
        round(
            row_w
            * 0.82
        )
    )

    if bars.width > max_bar_w:

        scale = (
            max_bar_w
            / bars.width
        )

        bars = bars.resize(
            (
                max_bar_w,
                int(
                    round(
                        bars.height
                        * scale
                    )
                ),
            ),
            Image.Resampling.LANCZOS,
        )

    BAR_GAP = 20

    out_w = max(
        row.width,
        bars.width,
    )

    out_h = (
        row.height
        + BAR_GAP
        + bars.height
    )

    out = Image.new(
        "RGB",
        (
            out_w,
            out_h,
        ),
        "white",
    )

    out.paste(
        row,
        (
            (
                out_w
                - row.width
            )
            // 2,
            0,
        ),
    )

    out.paste(
        bars,
        (
            (
                out_w
                - bars.width
            )
            // 2,
            row.height
            + BAR_GAP,
        ),
    )

    return trim_white(
        out,
        pad=5,
    )


def make_figure1():

    # ========================================================
    # A ? graph-constrained metacell states
    # ========================================================

    cluster = trim_white(
        open_rgb(CLUSTER),
        pad=5,
    )

    # ========================================================
    # B ? final directed trajectories
    # ========================================================

    direction_path = first_existing(
        DIRECTION_CANDIDATES
    )

    direction = build_direction_compact_figure1(
        direction_path
    )

    # ========================================================
    # C ? complete public-method benchmark summary
    # ========================================================

    benchmark = build_benchmark_three_panel()

    # ========================================================
    # Vertical layout
    #
    # A
    # ?????????????????????????????????????????????
    # cluster
    #
    # B
    # ?????????????????????????????????????????????
    # final trajectory
    #
    # C
    # ?????????????????????????????????????????????
    # a heatmap | b heatmap | c scatter
    #
    # ========================================================

    PAGE_W = 4200

    MARGIN = 90

    TITLE_H = 120
    OUTER_H = 66

    GROUP_GAP = 82

    A_MAX_H = 980
    B_MAX_H = 1200
    C_MAX_H = 780

    content_w = (
        PAGE_W
        - 2 * MARGIN
    )

    # --------------------------------------------------------
    # Scale all three groups to full manuscript width
    # --------------------------------------------------------

    cluster = fit(
        cluster,
        content_w,
        A_MAX_H,
    )

    direction = fit(
        direction,
        content_w,
        B_MAX_H,
    )

    benchmark = fit(
        benchmark,
        content_w,
        C_MAX_H,
    )

    PAGE_H = (
        MARGIN
        + TITLE_H

        + OUTER_H
        + cluster.height

        + GROUP_GAP

        + OUTER_H
        + direction.height

        + GROUP_GAP

        + OUTER_H
        + benchmark.height

        + MARGIN
    )

    canvas = Image.new(
        "RGB",
        (
            PAGE_W,
            PAGE_H,
        ),
        "white",
    )

    # ========================================================
    # Figure title
    # ========================================================

    centered_title(
        canvas,
        "NicheForest trajectory construction and benchmark performance",
        MARGIN,
    )

    # ========================================================
    # A
    # ========================================================

    y_a = (
        MARGIN
        + TITLE_H
    )

    add_outer_header(
        canvas,
        MARGIN,
        y_a,
        "A",
        "Graph-constrained metacell states",
    )

    x_a = (
        MARGIN
        + (
            content_w
            - cluster.width
        )
        // 2
    )

    canvas.paste(
        cluster,
        (
            x_a,
            y_a + OUTER_H,
        ),
    )

    # ========================================================
    # B
    # ========================================================

    y_b = (
        y_a
        + OUTER_H
        + cluster.height
        + GROUP_GAP
    )

    add_outer_header(
        canvas,
        MARGIN,
        y_b,
        "B",
        "Final directed trajectories",
    )

    x_b = (
        MARGIN
        + (
            content_w
            - direction.width
        )
        // 2
    )

    canvas.paste(
        direction,
        (
            x_b,
            y_b + OUTER_H,
        ),
    )

    # ========================================================
    # C
    # ========================================================

    y_c = (
        y_b
        + OUTER_H
        + direction.height
        + GROUP_GAP
    )

    add_outer_header(
        canvas,
        MARGIN,
        y_c,
        "C",
        "Unified public-method benchmark",
    )

    x_c = (
        MARGIN
        + (
            content_w
            - benchmark.width
        )
        // 2
    )

    canvas.paste(
        benchmark,
        (
            x_c,
            y_c + OUTER_H,
        ),
    )

    save_png_pdf(
        canvas,
        "Figure1_revised_vertical_trajectory_construction_and_benchmark",
    )


# ============================================================
# FIGURE 2
# ============================================================

def make_figure2():

    candidate = build_candidate_three_trajectories()

    soft = build_soft_without_heatmap()

    relation = trim_white(
        open_rgb(RELATION),
        pad=5,
    )

    refinement = build_refinement_first_row()

    # --------------------------------------------------------
    # Layout
    #
    # A — candidate R0/R1/R2, full width
    #
    # B — soft assignment      C — tree-tree relations
    #
    # D — before/after first row a-d, full width
    # --------------------------------------------------------

    PAGE_W = 4400

    MARGIN = 80
    COL_GAP = 85

    TITLE_H = 115
    OUTER_H = 60

    A_MAX_H = 760
    MID_MAX_H = 1250
    D_MAX_H = 760

    candidate = fit(
        candidate,
        PAGE_W - 2 * MARGIN,
        A_MAX_H,
    )

    mid_w = (
        PAGE_W
        - 2 * MARGIN
        - COL_GAP
    ) // 2

    soft = fit(
        soft,
        mid_w,
        MID_MAX_H,
    )

    relation = fit(
        relation,
        mid_w,
        MID_MAX_H,
    )

    refinement = fit(
        refinement,
        PAGE_W - 2 * MARGIN,
        D_MAX_H,
    )

    mid_h = max(
        soft.height,
        relation.height,
    )

    PAGE_H = (
        MARGIN
        + TITLE_H

        + OUTER_H
        + candidate.height

        + 85

        + OUTER_H
        + mid_h

        + 85

        + OUTER_H
        + refinement.height

        + MARGIN
    )

    canvas = Image.new(
        "RGB",
        (
            PAGE_W,
            PAGE_H,
        ),
        "white",
    )

    centered_title(
        canvas,
        "Trajectory structure, root assignment, and cross-trajectory relations",
        MARGIN,
    )

    # ========================================================
    # A Candidate root-specific trajectories
    # ========================================================

    y_a = (
        MARGIN
        + TITLE_H
    )

    add_outer_header(
        canvas,
        MARGIN,
        y_a,
        "A",
        "Root-specific candidate trajectories",
    )

    canvas.paste(
        candidate,
        (
            MARGIN
            + (
                PAGE_W
                - 2 * MARGIN
                - candidate.width
            )
            // 2,
            y_a + OUTER_H,
        ),
    )

    # ========================================================
    # B / C middle row
    # ========================================================

    y_mid = (
        y_a
        + OUTER_H
        + candidate.height
        + 85
    )

    # ---------------- B ----------------

    x_b = MARGIN

    add_outer_header(
        canvas,
        x_b,
        y_mid,
        "B",
        "Soft root assignment",
    )

    canvas.paste(
        soft,
        (
            x_b
            + (
                mid_w
                - soft.width
            )
            // 2,
            y_mid + OUTER_H,
        ),
    )

    # ---------------- C ----------------

    x_c = (
        MARGIN
        + mid_w
        + COL_GAP
    )

    add_outer_header(
        canvas,
        x_c,
        y_mid,
        "C",
        "Cross-trajectory relations",
    )

    canvas.paste(
        relation,
        (
            x_c
            + (
                mid_w
                - relation.width
            )
            // 2,
            y_mid + OUTER_H,
        ),
    )

    # ========================================================
    # D Tree refinement
    # ========================================================

    y_d = (
        y_mid
        + OUTER_H
        + mid_h
        + 85
    )

    add_outer_header(
        canvas,
        MARGIN,
        y_d,
        "D",
        "Representative trajectories before and after tree refinement",
    )

    canvas.paste(
        refinement,
        (
            MARGIN
            + (
                PAGE_W
                - 2 * MARGIN
                - refinement.width
            )
            // 2,
            y_d + OUTER_H,
        ),
    )

    save_png_pdf(
        canvas,
        "Figure2_revised_trajectory_structure_and_relations",
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("[RUN] Revised main-figure assembly")

    print("[1/2] Figure 1")
    make_figure1()

    print("[2/2] Figure 2")
    make_figure2()

    print("[FINAL] REVISED_MAIN_FIGURES_PASS")


if __name__ == "__main__":
    main()