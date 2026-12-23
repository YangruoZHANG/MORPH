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
    Figure 1C benchmark summary.

      a Mean unified scores                  heatmap
      b Dataset-wise score distributions    violin plots
      c Root-topology balance               scatter plot

    This deliberately avoids using two heatmaps in the same row.
    """

    bench_dir = (
        ROOT
        / "outputs"
        / "public_method_unified_benchmark"
        / "public_method_microfigures"
    )

    specs = [
        (
            "a",
            bench_dir
            / "public_02_unified_metric_heatmap.png",
        ),
        (
            "b",
            bench_dir
            / "public_04_dataset_score_violins.png",
        ),
        (
            "c",
            bench_dir
            / "public_07_root_topology_scatter.png",
        ),
    ]

    # --------------------------------------------------------
    # Fixed three-column geometry
    # --------------------------------------------------------

    COL_W = 1230
    BODY_H = 760
    HEADER_H = 44
    GAP = 50

    blocks = []

    for label, path in specs:

        panel = trim_white(
            open_rgb(path),
            pad=4,
        )

        # Fit without stretching.
        scale = min(
            COL_W / panel.width,
            BODY_H / panel.height,
        )

        panel = panel.resize(
            (
                max(
                    1,
                    int(round(panel.width * scale)),
                ),
                max(
                    1,
                    int(round(panel.height * scale)),
                ),
            ),
            Image.Resampling.LANCZOS,
        )

        block = Image.new(
            "RGB",
            (
                COL_W,
                HEADER_H + BODY_H,
            ),
            "white",
        )

        draw = ImageDraw.Draw(block)

        # Only the lowercase subpanel marker is added.
        # The source microfigure already contains its own title.
        draw.text(
            (
                5,
                5,
            ),
            label,
            fill="black",
            font=FONT_INNER,
        )

        px = (
            COL_W
            - panel.width
        ) // 2

        py = (
            HEADER_H
            + (
                BODY_H
                - panel.height
            )
            // 2
        )

        block.paste(
            panel,
            (
                px,
                py,
            ),
        )

        blocks.append(
            block
        )

    out_w = (
        3 * COL_W
        + 2 * GAP
    )

    out_h = (
        HEADER_H
        + BODY_H
    )

    out = Image.new(
        "RGB",
        (
            out_w,
            out_h,
        ),
        "white",
    )

    x = 0

    for block in blocks:

        out.paste(
            block,
            (
                x,
                0,
            ),
        )

        x += (
            COL_W
            + GAP
        )

    return trim_white(
        out,
        pad=5,
    )

def build_direction_compact_figure1(direction_path):
    """
    Figure 1B

      a Spatial pseudotime
      b Raw-cell UMAP pseudotime
      c Root-wise direction summary

    Panel c is a compact quantitative dashboard rather than
    a sparse coordinate plot.
    """

    src = open_rgb(direction_path)

    w, h = src.size

    # ========================================================
    # Extract spatial / UMAP panels only.
    # Original long root bars are discarded and redrawn below.
    # ========================================================

    body = src.crop(
        (
            0,
            0,
            w,
            int(round(h * 0.80)),
        )
    )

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
        pad=5,
    )

    umap = trim_white(
        umap,
        pad=5,
    )

    # ========================================================
    # Layout
    # ========================================================

    SPATIAL_W = 1380
    UMAP_W = 950
    AUDIT_W = 980

    PANEL_H = 800
    GAP = 42

    def fit_box(img, max_w, max_h):

        scale = min(
            max_w / img.width,
            max_h / img.height,
        )

        return img.resize(
            (
                max(
                    1,
                    int(round(img.width * scale)),
                ),
                max(
                    1,
                    int(round(img.height * scale)),
                ),
            ),
            Image.Resampling.LANCZOS,
        )

    spatial = fit_box(
        spatial,
        SPATIAL_W,
        PANEL_H,
    )

    umap = fit_box(
        umap,
        UMAP_W,
        PANEL_H,
    )

    # ========================================================
    # c ? root-wise quantitative dashboard
    # ========================================================

    audit = Image.new(
        "RGB",
        (
            AUDIT_W,
            PANEL_H,
        ),
        "white",
    )

    draw = ImageDraw.Draw(audit)

    title_font = load_font(28, True)
    root_font = load_font(21, True)
    metric_font = load_font(17, True)
    text_font = load_font(16, False)
    value_font = load_font(17, True)
    tiny_font = load_font(14, False)

    draw.text(
        (
            16,
            10,
        ),
        "c  Root-wise direction summary",
        fill="black",
        font=title_font,
    )

    roots = [
        {
            "name": "R0: C13",
            "coverage": 0.506,
            "directed": 808,
            "assessed": 1096,
            "components": 15,
            "color": (194, 45, 59),
        },
        {
            "name": "R1: C00",
            "coverage": 0.343,
            "directed": 583,
            "assessed": 791,
            "components": 12,
            "color": (37, 99, 190),
        },
        {
            "name": "R2: C21",
            "coverage": 0.611,
            "directed": 582,
            "assessed": 840,
            "components": 14,
            "color": (30, 135, 80),
        },
    ]

    def blend(color, amount):

        return tuple(
            int(
                round(
                    c
                    + (
                        255 - c
                    )
                    * amount
                )
            )
            for c in color
        )

    # ========================================================
    # Global metric headers
    # ========================================================

    LABEL_X = 24
    BAR_X = 245
    BAR_W = 620

    draw.text(
        (
            BAR_X,
            78,
        ),
        "U coverage",
        fill=(65, 65, 65),
        font=metric_font,
    )

    draw.text(
        (
            BAR_X,
            112,
        ),
        "Direction among assessed edges",
        fill=(65, 65, 65),
        font=metric_font,
    )

    # small direction legend
    legend_x = 665

    draw.rectangle(
        (
            legend_x,
            83,
            legend_x + 15,
            98,
        ),
        fill=(95, 95, 95),
    )

    draw.text(
        (
            legend_x + 22,
            79,
        ),
        "directed",
        fill=(85, 85, 85),
        font=tiny_font,
    )

    legend_x2 = 790

    draw.rectangle(
        (
            legend_x2,
            83,
            legend_x2 + 15,
            98,
        ),
        fill=(220, 223, 227),
    )

    draw.text(
        (
            legend_x2 + 22,
            79,
        ),
        "unresolved",
        fill=(85, 85, 85),
        font=tiny_font,
    )

    # ========================================================
    # Root cards
    # ========================================================

    row_tops = [
        155,
        365,
        575,
    ]

    for index, (root, y0) in enumerate(
        zip(
            roots,
            row_tops,
        )
    ):

        color = root["color"]

        directed_fraction = (
            root["directed"]
            / root["assessed"]
        )

        unresolved_fraction = (
            1.0
            - directed_fraction
        )

        # ----------------------------------------------------
        # Very subtle row background
        # ----------------------------------------------------

        draw.rounded_rectangle(
            (
                10,
                y0 - 12,
                AUDIT_W - 12,
                y0 + 165,
            ),
            radius=12,
            fill=(250, 250, 250),
            outline=(238, 240, 242),
            width=2,
        )

        # ----------------------------------------------------
        # Root identity
        # ----------------------------------------------------

        draw.text(
            (
                LABEL_X,
                y0 + 10,
            ),
            root["name"],
            fill=color,
            font=root_font,
        )

        draw.text(
            (
                LABEL_X,
                y0 + 45,
            ),
            f'{root["components"]} components',
            fill=(100, 100, 100),
            font=text_font,
        )

        draw.text(
            (
                LABEL_X,
                y0 + 76,
            ),
            f'{root["directed"]}/{root["assessed"]}',
            fill=(105, 105, 105),
            font=tiny_font,
        )

        draw.text(
            (
                LABEL_X,
                y0 + 98,
            ),
            "directed / assessed",
            fill=(130, 130, 130),
            font=tiny_font,
        )

        # ----------------------------------------------------
        # Coverage bar
        # ----------------------------------------------------

        cov_y = y0 + 26
        BAR_H = 22

        draw.rounded_rectangle(
            (
                BAR_X,
                cov_y,
                BAR_X + BAR_W,
                cov_y + BAR_H,
            ),
            radius=11,
            fill=(231, 234, 237),
        )

        cov_w = int(
            round(
                BAR_W
                * root["coverage"]
            )
        )

        draw.rounded_rectangle(
            (
                BAR_X,
                cov_y,
                BAR_X + cov_w,
                cov_y + BAR_H,
            ),
            radius=11,
            fill=color,
        )

        cov_text = (
            f'{root["coverage"] * 100:.1f}%'
        )

        draw.text(
            (
                BAR_X + BAR_W + 15,
                cov_y - 2,
            ),
            cov_text,
            fill=color,
            font=value_font,
        )

        # ----------------------------------------------------
        # Direction stacked bar
        # =================================================----

        dir_y = y0 + 91

        directed_w = int(
            round(
                BAR_W
                * directed_fraction
            )
        )

        unresolved_w = (
            BAR_W
            - directed_w
        )

        # full base
        draw.rounded_rectangle(
            (
                BAR_X,
                dir_y,
                BAR_X + BAR_W,
                dir_y + BAR_H,
            ),
            radius=11,
            fill=(222, 225, 228),
        )

        # directed segment
        draw.rounded_rectangle(
            (
                BAR_X,
                dir_y,
                BAR_X + directed_w,
                dir_y + BAR_H,
            ),
            radius=11,
            fill=color,
        )

        # unresolved segment gets a very light root tint
        if unresolved_w > 0:

            unresolved_color = blend(
                color,
                0.78,
            )

            draw.rectangle(
                (
                    BAR_X + directed_w,
                    dir_y,
                    BAR_X + BAR_W,
                    dir_y + BAR_H,
                ),
                fill=unresolved_color,
            )

        # separator
        draw.line(
            (
                BAR_X + directed_w,
                dir_y - 2,
                BAR_X + directed_w,
                dir_y + BAR_H + 2,
            ),
            fill="white",
            width=2,
        )

        # Direction labels
        dir_text = (
            f'{directed_fraction * 100:.1f}% directed'
        )

        unres_text = (
            f'{unresolved_fraction * 100:.1f}% unresolved'
        )

        draw.text(
            (
                BAR_X,
                dir_y + 31,
            ),
            dir_text,
            fill=color,
            font=value_font,
        )

        bbox = draw.textbbox(
            (
                0,
                0,
            ),
            unres_text,
            font=text_font,
        )

        tw = (
            bbox[2]
            - bbox[0]
        )

        draw.text(
            (
                BAR_X
                + BAR_W
                - tw,
                dir_y + 32,
            ),
            unres_text,
            fill=(105, 105, 105),
            font=text_font,
        )

    # ========================================================
    # Assemble a / b / c
    # ========================================================

    ROW_W = (
        SPATIAL_W
        + GAP
        + UMAP_W
        + GAP
        + AUDIT_W
    )

    row = Image.new(
        "RGB",
        (
            ROW_W,
            PANEL_H,
        ),
        "white",
    )

    # Spatial
    spatial_x = (
        SPATIAL_W
        - spatial.width
    ) // 2

    spatial_y = (
        PANEL_H
        - spatial.height
    ) // 2

    row.paste(
        spatial,
        (
            spatial_x,
            spatial_y,
        ),
    )

    # UMAP
    umap_col_x = (
        SPATIAL_W
        + GAP
    )

    umap_x = (
        umap_col_x
        + (
            UMAP_W
            - umap.width
        )
        // 2
    )

    umap_y = (
        PANEL_H
        - umap.height
    ) // 2

    row.paste(
        umap,
        (
            umap_x,
            umap_y,
        ),
    )

    # audit
    audit_x = (
        SPATIAL_W
        + GAP
        + UMAP_W
        + GAP
    )

    row.paste(
        audit,
        (
            audit_x,
            0,
        ),
    )

    # ========================================================
    # Root pseudotime bars
    # ========================================================

    visual_w = (
        SPATIAL_W
        + GAP
        + UMAP_W
    )

    BAR_AREA_H = 105

    bars = Image.new(
        "RGB",
        (
            visual_w,
            BAR_AREA_H,
        ),
        "white",
    )

    bd = ImageDraw.Draw(
        bars
    )

    root_specs = [
        (
            "R0: C13",
            (194, 45, 59),
        ),
        (
            "R1: C00",
            (37, 99, 190),
        ),
        (
            "R2: C21",
            (30, 135, 80),
        ),
    ]

    bar_gap = 30

    bar_w = (
        visual_w
        - 2 * bar_gap
    ) // 3

    bar_y = 31
    bar_h = 16

    root_label_font = load_font(
        16,
        True,
    )

    tiny = load_font(
        13,
        False,
    )

    for i, (name, color) in enumerate(
        root_specs
    ):

        x0 = (
            i
            * (
                bar_w
                + bar_gap
            )
        )

        for xx in range(
            bar_w
        ):

            frac = (
                xx
                / max(
                    bar_w - 1,
                    1,
                )
            )

            col = blend(
                color,
                0.62 * frac,
            )

            bd.line(
                (
                    x0 + xx,
                    bar_y,
                    x0 + xx,
                    bar_y + bar_h,
                ),
                fill=col,
                width=1,
            )

        bbox = bd.textbbox(
            (
                0,
                0,
            ),
            name,
            font=root_label_font,
        )

        tw = (
            bbox[2]
            - bbox[0]
        )

        bd.text(
            (
                x0
                + (
                    bar_w
                    - tw
                )
                // 2,
                6,
            ),
            name,
            fill=color,
            font=root_label_font,
        )

        bd.text(
            (
                x0,
                bar_y + 23,
            ),
            "early",
            fill=(75, 75, 75),
            font=tiny,
        )

        bbox = bd.textbbox(
            (
                0,
                0,
            ),
            "late",
            font=tiny,
        )

        late_w = (
            bbox[2]
            - bbox[0]
        )

        bd.text(
            (
                x0
                + bar_w
                - late_w,
                bar_y + 23,
            ),
            "late",
            fill=(75, 75, 75),
            font=tiny,
        )

    # ========================================================
    # Final B block
    # ========================================================

    out = Image.new(
        "RGB",
        (
            ROW_W,
            PANEL_H
            + BAR_AREA_H,
        ),
        "white",
    )

    out.paste(
        row,
        (
            0,
            0,
        ),
    )

    out.paste(
        bars,
        (
            0,
            PANEL_H,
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

    GROUP_GAP = 68

    A_MAX_H = 980
    B_MAX_H = 1050
    C_MAX_H = 900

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