import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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
    """
    Figure 2A.

    Source candidate overview:
        spatial | R0
        R1      | R2

    Keep only R0/R1/R2.

    Manuscript layout:
        a = left aligned
        b = centered
        c = right aligned

    The three panels are deliberately separated horizontally.
    """

    src = open_rgb(CANDIDATE)

    sw, sh = src.size

    # ========================================================
    # Correct source quadrants
    # ========================================================

    r0 = src.crop(
        (
            int(round(sw * 0.500)),
            0,
            sw,
            int(round(sh * 0.500)),
        )
    )

    r1 = src.crop(
        (
            0,
            int(round(sh * 0.500)),
            int(round(sw * 0.500)),
            sh,
        )
    )

    r2 = src.crop(
        (
            int(round(sw * 0.500)),
            int(round(sh * 0.500)),
            sw,
            sh,
        )
    )

    source_panels = [
        r0,
        r1,
        r2,
    ]

    titles = [
        "a  Root-specific trajectory R0",
        "b  Root-specific trajectory R1",
        "c  Root-specific trajectory R2",
    ]

    cleaned = []

    # ========================================================
    # Remove ONLY old source titles.
    # Preserve upper-right legends.
    # ========================================================

    for pane in source_panels:

        pane = trim_white(
            pane,
            pad=3,
        )

        pw, ph = pane.size

        draw = ImageDraw.Draw(
            pane
        )

        # Old source title is upper-left.
        # Legend is upper-right, so do not erase that region.
        draw.rectangle(
            (
                0,
                0,
                int(round(pw * 0.70)),
                int(round(ph * 0.075)),
            ),
            fill="white",
        )

        pane = trim_white(
            pane,
            pad=3,
        )

        cleaned.append(
            pane
        )

    # ========================================================
    # Wider A canvas:
    #
    # left panel touches left side;
    # middle panel is truly centered;
    # right panel touches right side.
    # ========================================================

    CANVAS_W = 4500

    PANEL_W = 1260
    PANEL_H = 720

    HEADER_H = 82

    title_font = load_font(
        40,
        True,
    )

    panel_blocks = []

    for pane, title in zip(
        cleaned,
        titles,
    ):

        scale = min(
            PANEL_W / pane.width,
            PANEL_H / pane.height,
        )

        pane = pane.resize(
            (
                int(round(pane.width * scale)),
                int(round(pane.height * scale)),
            ),
            Image.Resampling.LANCZOS,
        )

        block = Image.new(
            "RGB",
            (
                PANEL_W,
                HEADER_H + PANEL_H,
            ),
            "white",
        )

        bd = ImageDraw.Draw(
            block
        )

        # Large, consistent manuscript subtitle
        bd.text(
            (
                2,
                12,
            ),
            title,
            fill="black",
            font=title_font,
        )

        # Center plot inside each panel body
        px = (
            PANEL_W
            - pane.width
        ) // 2

        py = (
            HEADER_H
            + (
                PANEL_H
                - pane.height
            )
            // 2
        )

        block.paste(
            pane,
            (
                px,
                py,
            ),
        )

        panel_blocks.append(
            block
        )

    # ========================================================
    # Explicit positions ? NOT equal-gap concatenation
    # ========================================================

    block_w = PANEL_W

    x_a = 0

    x_b = (
        CANVAS_W
        - block_w
    ) // 2

    x_c = (
        CANVAS_W
        - block_w
    )

    out_h = (
        HEADER_H
        + PANEL_H
    )

    out = Image.new(
        "RGB",
        (
            CANVAS_W,
            out_h,
        ),
        "white",
    )

    out.paste(
        panel_blocks[0],
        (
            x_a,
            0,
        ),
    )

    out.paste(
        panel_blocks[1],
        (
            x_b,
            0,
        ),
    )

    out.paste(
        panel_blocks[2],
        (
            x_c,
            0,
        ),
    )

    return out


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




def build_relation_compact():
    """
    Figure 2C.

    Keep the accepted left-main/right-zoom layout.
    Only reduce the internal vertical gap above the main relation map.
    """

    import numpy as _np

    src = open_rgb(RELATION)

    sw, sh = src.size

    # ========================================================
    # Detect separator between main panel and complete zoom column
    # ========================================================

    arr = _np.asarray(src.convert("RGB"))

    ink = _np.any(
        arr < 245,
        axis=2,
    )

    col_density = ink.mean(axis=0)

    search_lo = int(round(sw * 0.70))
    search_hi = int(round(sw * 0.88))

    blank = (
        col_density[search_lo:search_hi]
        < 0.004
    )

    runs = []
    run_start = None

    for idx, flag in enumerate(blank):

        if flag and run_start is None:
            run_start = idx

        elif not flag and run_start is not None:
            runs.append(
                (
                    run_start,
                    idx - 1,
                )
            )
            run_start = None

    if run_start is not None:
        runs.append(
            (
                run_start,
                len(blank) - 1,
            )
        )

    runs = [
        r
        for r in runs
        if (
            r[1]
            - r[0]
            + 1
        ) >= 4
    ]

    if runs:
        best = max(
            runs,
            key=lambda r: r[1] - r[0],
        )

        boundary = (
            search_lo
            + best[1]
            + 1
        )

    else:
        boundary = int(round(sw * 0.775))

    # ========================================================
    # Main relation map
    # ========================================================

    main = src.crop(
        (
            0,
            0,
            boundary,
            sh,
        )
    )

    main = trim_white(
        main,
        pad=3,
    )

    # ========================================================
    # Compress ONLY the blank band between the small title
    # and the actual plotting region.
    # ========================================================

    ma = _np.asarray(main.convert("RGB"))

    row_ink = _np.any(
        ma < 245,
        axis=2,
    ).mean(axis=1)

    mh = main.height

    lo = int(round(mh * 0.025))
    hi = int(round(mh * 0.23))

    is_blank = (
        row_ink[lo:hi]
        < 0.006
    )

    gap_runs = []
    rs = None

    for idx, flag in enumerate(is_blank):

        if flag and rs is None:
            rs = idx

        elif not flag and rs is not None:
            gap_runs.append(
                (
                    rs,
                    idx - 1,
                )
            )
            rs = None

    if rs is not None:
        gap_runs.append(
            (
                rs,
                len(is_blank) - 1,
            )
        )

    # Only remove a genuine sizeable internal white band.
    gap_runs = [
        r
        for r in gap_runs
        if (
            r[1]
            - r[0]
            + 1
        ) >= 10
    ]

    if gap_runs:

        gs, ge = max(
            gap_runs,
            key=lambda r: r[1] - r[0],
        )

        gs += lo
        ge += lo

        KEEP_GAP = 7

        upper = main.crop(
            (
                0,
                0,
                main.width,
                gs,
            )
        )

        lower = main.crop(
            (
                0,
                ge + 1,
                main.width,
                main.height,
            )
        )

        compact = Image.new(
            "RGB",
            (
                main.width,
                upper.height
                + KEEP_GAP
                + lower.height,
            ),
            "white",
        )

        compact.paste(
            upper,
            (
                0,
                0,
            ),
        )

        compact.paste(
            lower,
            (
                0,
                upper.height + KEEP_GAP,
            ),
        )

        main = compact

        print(
            "[C] compressed internal title-to-map gap:",
            ge - gs + 1,
            "px ->",
            KEEP_GAP,
            "px",
        )

    # ========================================================
    # Complete zoom column: DO NOT split/crop its cards
    # ========================================================

    zoom_col = src.crop(
        (
            boundary,
            0,
            sw,
            sh,
        )
    )

    zoom_col = trim_white(
        zoom_col,
        pad=3,
    )

    # ========================================================
    # Keep current accepted visual scale
    # ========================================================

    MAIN_W = 1870
    MAIN_H = 1110

    ZOOM_W = 510
    GAP = 22

    main = fit(
        main,
        MAIN_W,
        MAIN_H,
    )

    # Scale complete zoom column relative to main height
    scale_h = (
        main.height
        / zoom_col.height
    )

    zw = int(
        round(
            zoom_col.width
            * scale_h
        )
    )

    zh = main.height

    if zw > ZOOM_W:

        scale = (
            ZOOM_W
            / zoom_col.width
        )

        zw = ZOOM_W

        zh = int(
            round(
                zoom_col.height
                * scale
            )
        )

    zoom_col = zoom_col.resize(
        (
            zw,
            zh,
        ),
        Image.Resampling.LANCZOS,
    )

    # ========================================================
    # TOP ALIGN
    # ========================================================

    out_h = max(
        main.height,
        zoom_col.height,
    )

    out = Image.new(
        "RGB",
        (
            main.width
            + GAP
            + zoom_col.width,
            out_h,
        ),
        "white",
    )

    out.paste(
        main,
        (
            0,
            0,
        ),
    )

    out.paste(
        zoom_col,
        (
            main.width + GAP,
            0,
        ),
    )

    return trim_white(
        out,
        pad=3,
    )

def build_refinement_first_row():
    """
    Figure 2D.

    Four clean first-row panels:
        a UMAP Before
        b UMAP After
        c Spatial Before
        d Spatial After

    Source titles are explicitly removed before the unified
    manuscript titles are added.
    """

    src = open_rgb(REFINEMENT)

    sw, sh = src.size

    # ========================================================
    # Get first row only
    # ========================================================

    aspect = sh / max(sw, 1)

    if aspect > 0.55:
        row = src.crop(
            (
                0,
                0,
                sw,
                int(round(sh * 0.255)),
            )
        )
    else:
        row = src.copy()

    rw, rh = row.size

    # ========================================================
    # Four columns
    # ========================================================

    edges = [
        0,
        int(round(rw * 0.25)),
        int(round(rw * 0.50)),
        int(round(rw * 0.75)),
        rw,
    ]

    bodies = []

    for i in range(4):

        pane = row.crop(
            (
                edges[i],
                0,
                edges[i + 1],
                rh,
            )
        ).convert("RGB")

        pw, ph = pane.size

        # ----------------------------------------------------
        # IMPORTANT:
        # remove the ENTIRE original title/legend band.
        #
        # Previous 10.5% was insufficient for c/d.
        # 17.5% safely removes:
        #   - old a/b/c/d
        #   - old panel titles
        #   - old shared legend fragments
        #
        # Plot body and axes remain.
        # ----------------------------------------------------

        pane = pane.crop(
            (
                0,
                int(round(ph * 0.175)),
                pw,
                ph,
            )
        )

        pane = trim_white(
            pane,
            pad=3,
        )

        bodies.append(pane)

    # ========================================================
    # Controlled manuscript layout
    # ========================================================

    CELL_W = 1010
    BODY_H = 790

    GAP = 45

    LEGEND_H = 46
    TITLE_H = 55

    titles = [
        "a  UMAP Before",
        "b  UMAP After",
        "c  Spatial Before",
        "d  Spatial After",
    ]

    title_font = load_font(27, True)
    legend_font = load_font(18, False)

    resized = []

    for pane in bodies:

        scale = min(
            CELL_W / pane.width,
            BODY_H / pane.height,
        )

        pane = pane.resize(
            (
                int(round(pane.width * scale)),
                int(round(pane.height * scale)),
            ),
            Image.Resampling.LANCZOS,
        )

        resized.append(pane)

    total_w = (
        CELL_W * 4
        + GAP * 3
    )

    total_h = (
        LEGEND_H
        + TITLE_H
        + BODY_H
    )

    out = Image.new(
        "RGB",
        (
            total_w,
            total_h,
        ),
        "white",
    )

    draw = ImageDraw.Draw(out)

    # ========================================================
    # One shared legend, ABOVE all four titles
    # ========================================================

    legend_items = [
        ("Other root paths / context", (170, 177, 185)),
        ("R0: C13", (194, 45, 59)),
        ("R1: C00", (37, 99, 190)),
        ("R2: C21", (30, 135, 80)),
    ]

    line_w = 48
    item_gap = 34

    item_widths = []

    for text, _ in legend_items:

        bb = draw.textbbox(
            (0, 0),
            text,
            font=legend_font,
        )

        item_widths.append(
            line_w
            + 9
            + bb[2] - bb[0]
        )

    legend_total = (
        sum(item_widths)
        + item_gap * (len(item_widths) - 1)
    )

    lx = (total_w - legend_total) // 2
    ly = 14

    for (text, color), width in zip(
        legend_items,
        item_widths,
    ):

        draw.line(
            (
                lx,
                ly + 8,
                lx + line_w,
                ly + 8,
            ),
            fill=color,
            width=5,
        )

        draw.text(
            (
                lx + line_w + 9,
                ly - 2,
            ),
            text,
            fill=(50, 50, 50),
            font=legend_font,
        )

        lx += width + item_gap

    # ========================================================
    # All four titles use EXACT SAME y
    # ========================================================

    title_y = LEGEND_H + 8
    body_y = LEGEND_H + TITLE_H

    for i, (title, pane) in enumerate(
        zip(titles, resized)
    ):

        cell_x = i * (CELL_W + GAP)

        draw.text(
            (
                cell_x + 4,
                title_y,
            ),
            title,
            fill="black",
            font=title_font,
        )

        px = (
            cell_x
            + (CELL_W - pane.width) // 2
        )

        # all plot bodies top aligned
        py = body_y + 2

        out.paste(
            pane,
            (
                px,
                py,
            ),
        )

    return trim_white(
        out,
        pad=3,
    )

def build_benchmark_three_panel():
    """
    Figure 1C

      a Mean unified scores
      b Dataset-wise score distributions
      c Root-topology balance

    All three subpanel labels/titles use one unified manuscript
    typography. Existing source titles are removed where necessary.
    """

    bench_dir = (
        ROOT
        / "outputs"
        / "public_method_unified_benchmark"
        / "public_method_microfigures"
    )

    specs = [
        {
            "label": "a",
            "title": "Mean unified scores",
            "path": (
                bench_dir
                / "public_02_unified_metric_heatmap.png"
            ),
            "remove_source_title": True,
            "crop_top": 0.105,
        },
        {
            "label": "b",
            "title": "Dataset-wise score distributions",
            "path": (
                bench_dir
                / "public_04_dataset_score_violins.png"
            ),
            "remove_source_title": False,
            "crop_top": 0.0,
        },
        {
            "label": "c",
            "title": "Root-topology balance",
            "path": (
                bench_dir
                / "public_07_root_topology_scatter.png"
            ),
            "remove_source_title": True,
            "crop_top": 0.105,
        },
    ]

    # ========================================================
    # Fixed three-column manuscript geometry
    # ========================================================

    COL_W = 1230
    HEADER_H = 82
    BODY_H = 735
    GAP = 48

    header_font = load_font(
        31,
        True,
    )

    blocks = []

    for spec in specs:

        panel = trim_white(
            open_rgb(spec["path"]),
            pad=4,
        )

        # ----------------------------------------------------
        # Remove source-level overall title for a / c.
        #
        # Violin panel b keeps its internal metric labels:
        # Composite / PT |SR| / Direction / Topology
        # ----------------------------------------------------

        if spec["remove_source_title"]:

            pw, ph = panel.size

            top_px = int(
                round(
                    ph
                    * spec["crop_top"]
                )
            )

            panel = panel.crop(
                (
                    0,
                    top_px,
                    pw,
                    ph,
                )
            )

            panel = trim_white(
                panel,
                pad=3,
            )

        # ----------------------------------------------------
        # Fit image below standardized manuscript title
        # ----------------------------------------------------

        scale = min(
            COL_W / panel.width,
            BODY_H / panel.height,
        )

        panel = panel.resize(
            (
                max(
                    1,
                    int(
                        round(
                            panel.width
                            * scale
                        )
                    ),
                ),
                max(
                    1,
                    int(
                        round(
                            panel.height
                            * scale
                        )
                    ),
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

        draw = ImageDraw.Draw(
            block
        )

        # ----------------------------------------------------
        # Unified lower-case label + descriptive title
        # ----------------------------------------------------

        draw.text(
            (
                7,
                13,
            ),
            f'{spec["label"]}  {spec["title"]}',
            fill="black",
            font=header_font,
        )

        # ----------------------------------------------------
        # Center source figure inside body area
        # ----------------------------------------------------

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

    # ========================================================
    # Assemble a / b / c
    # ========================================================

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
    c Component-wise direction resolution

    Panel c is based on the real component-level frozen direction
    outputs. Each point is one component.
    """

    src = open_rgb(direction_path)

    w, h = src.size

    # ========================================================
    # Extract spatial and UMAP panels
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

    spatial = trim_white(spatial, pad=5)
    umap = trim_white(umap, pad=5)

    # ========================================================
    # Layout
    # ========================================================

    SPATIAL_W = 1380
    UMAP_W = 950
    AUDIT_W = 1000

    PANEL_H = 800
    GAP = 42

    def fit_box(img, max_w, max_h):

        scale = min(
            max_w / img.width,
            max_h / img.height,
        )

        return img.resize(
            (
                max(1, int(round(img.width * scale))),
                max(1, int(round(img.height * scale))),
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
    # Locate actual frozen component-level direction table
    # ========================================================

    candidates = list(
        (ROOT / "outputs").rglob(
            "ALL7_DIRECTED_COMPONENT_MST_EDGES.csv"
        )
    )

    if not candidates:
        raise FileNotFoundError(
            "ALL7_DIRECTED_COMPONENT_MST_EDGES.csv was not found under outputs."
        )

    def score_path(path):

        txt = str(path).lower()

        score = 0

        if "v7_8_1" in txt:
            score += 10

        if "direction" in txt:
            score += 5

        return (
            score,
            path.stat().st_mtime,
        )

    edge_path = sorted(
        candidates,
        key=score_path,
        reverse=True,
    )[0]

    print("[B-c DATA]", edge_path)

    edge_df = pd.read_csv(edge_path)

    required = {
        "dataset",
        "root_cluster",
        "component_id",
        "direction_status",
    }

    missing = required - set(edge_df.columns)

    if missing:
        raise ValueError(
            "Missing columns in direction table: "
            + ", ".join(sorted(missing))
        )

    df = edge_df[
        edge_df["dataset"].astype(str)
        == "xenium_breast"
    ].copy()

    if df.empty:
        raise ValueError(
            "No xenium_breast rows found in direction table."
        )

    # ========================================================
    # Detect the formal directed status
    # ========================================================

    status_text = (
        df["direction_status"]
        .astype(str)
        .str.lower()
    )

    df["is_directed"] = (
        status_text.str.contains("outward", regex=False)
        | status_text.eq("directed")
        | status_text.eq("resolved")
    ).astype(float)

    if df["is_directed"].sum() == 0:

        statuses = sorted(
            df["direction_status"]
            .astype(str)
            .unique()
            .tolist()
        )

        raise ValueError(
            "Could not identify directed edges. "
            "Observed direction_status values: "
            + repr(statuses)
        )

    group_cols = [
        "root_cluster",
        "component_id",
    ]

    if "component_hash" in df.columns:
        group_cols.append(
            "component_hash"
        )

    component = (
        df
        .groupby(
            group_cols,
            dropna=False,
            sort=False,
        )
        .agg(
            n_edges=("direction_status", "size"),
            n_directed=("is_directed", "sum"),
        )
        .reset_index()
    )

    component["directed_fraction"] = (
        component["n_directed"]
        / component["n_edges"]
    )

    # Keep current breast root order
    roots = [
        "C13",
        "C00",
        "C21",
    ]

    labels = [
        "R0: C13",
        "R1: C00",
        "R2: C21",
    ]

    colors = [
        "#C52F3E",
        "#2563B8",
        "#1F8B57",
    ]

    values = []
    weighted_values = []
    counts = []

    for root in roots:

        one = component[
            component["root_cluster"].astype(str)
            == root
        ].copy()

        if one.empty:
            raise ValueError(
                "No component rows found for root " + root
            )

        vals = (
            pd.to_numeric(
                one["directed_fraction"],
                errors="coerce",
            )
            .dropna()
            .to_numpy(float)
        )

        values.append(vals)

        weighted = (
            one["n_directed"].sum()
            / one["n_edges"].sum()
        )

        weighted_values.append(
            float(weighted)
        )

        counts.append(
            len(vals)
        )

        print(
            "[B-c]",
            root,
            "components=",
            len(vals),
            "weighted=",
            round(float(weighted), 4),
        )

    # ========================================================
    # SCI-style violin panel:
    #
    # violin = component distribution
    # points = individual components
    # black line = IQR
    # black tick = median
    # diamond = edge-weighted root value
    # ========================================================

    fig, ax = plt.subplots(
        figsize=(5.25, 4.15),
        dpi=220,
    )

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    x = np.arange(3)

    vp = ax.violinplot(
        values,
        positions=x,
        widths=0.72,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        bw_method=0.35,
    )

    for body_artist, color in zip(
        vp["bodies"],
        colors,
    ):

        body_artist.set_facecolor(color)
        body_artist.set_edgecolor(color)
        body_artist.set_alpha(0.26)
        body_artist.set_linewidth(1.3)

    rng = np.random.default_rng(20260807)

    for i, (
        vals,
        color,
        weighted,
        n_comp,
    ) in enumerate(
        zip(
            values,
            colors,
            weighted_values,
            counts,
        )
    ):

        jitter = rng.uniform(
            -0.10,
            0.10,
            len(vals),
        )

        # individual formal components
        ax.scatter(
            np.full(len(vals), i) + jitter,
            vals,
            s=27,
            color=color,
            alpha=0.86,
            edgecolor="white",
            linewidth=0.45,
            zorder=4,
        )

        q1, median, q3 = np.quantile(
            vals,
            [
                0.25,
                0.50,
                0.75,
            ],
        )

        # IQR
        ax.vlines(
            i,
            q1,
            q3,
            color="#222222",
            linewidth=3.2,
            zorder=5,
        )

        # median
        ax.hlines(
            median,
            i - 0.11,
            i + 0.11,
            color="#222222",
            linewidth=2.2,
            zorder=6,
        )

        # edge-weighted root value
        ax.scatter(
            i,
            weighted,
            marker="D",
            s=67,
            color=color,
            edgecolor="#111111",
            linewidth=0.8,
            zorder=7,
        )

        ax.text(
            i,
            -0.105,
            "n=" + str(n_comp),
            ha="center",
            va="top",
            fontsize=8,
            color="#666666",
        )

    ax.set_xlim(
        -0.55,
        2.55,
    )

    ax.set_ylim(
        0,
        1.04,
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        labels,
        fontsize=9.5,
        fontweight="semibold",
    )

    ax.set_ylabel(
        "Directed edge fraction",
        fontsize=9.5,
    )

    ax.set_yticks(
        [
            0,
            0.25,
            0.50,
            0.75,
            1.00,
        ]
    )

    ax.tick_params(
        axis="y",
        labelsize=8.5,
    )

    ax.tick_params(
        axis="x",
        length=0,
        pad=7,
    )

    ax.grid(
        axis="y",
        color="#E5E7EB",
        linewidth=0.75,
        zorder=0,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")

    ax.set_title(
        "c  Component-wise direction resolution",
        loc="left",
        fontsize=11.5,
        fontweight="bold",
        pad=11,
    )

    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor="#777777",
            markeredgecolor="white",
            markersize=5.5,
            label="Component",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="None",
            markerfacecolor="#777777",
            markeredgecolor="#111111",
            markersize=5.5,
            label="Edge-weighted root value",
        ),
        Line2D(
            [0],
            [0],
            color="#222222",
            linewidth=2.8,
            label="Median / IQR",
        ),
    ]

    ax.legend(
        handles=legend,
        frameon=False,
        fontsize=7.3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        handletextpad=0.4,
        columnspacing=0.9,
    )

    fig.tight_layout(
        pad=0.65
    )

    buffer = io.BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=220,
        bbox_inches="tight",
        facecolor="white",
        pad_inches=0.04,
    )

    plt.close(fig)

    buffer.seek(0)

    audit = Image.open(
        buffer
    ).convert("RGB")

    audit = trim_white(
        audit,
        pad=5,
    )

    audit = fit_box(
        audit,
        AUDIT_W,
        PANEL_H,
    )

    # ========================================================
    # Assemble row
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

    sx = (
        SPATIAL_W
        - spatial.width
    ) // 2

    sy = (
        PANEL_H
        - spatial.height
    ) // 2

    row.paste(
        spatial,
        (
            sx,
            sy,
        ),
    )

    umap_col_x = (
        SPATIAL_W
        + GAP
    )

    ux = (
        umap_col_x
        + (
            UMAP_W
            - umap.width
        )
        // 2
    )

    uy = (
        PANEL_H
        - umap.height
    ) // 2

    row.paste(
        umap,
        (
            ux,
            uy,
        ),
    )

    audit_col_x = (
        SPATIAL_W
        + GAP
        + UMAP_W
        + GAP
    )

    axx = (
        audit_col_x
        + (
            AUDIT_W
            - audit.width
        )
        // 2
    )

    ayy = (
        PANEL_H
        - audit.height
    ) // 2

    row.paste(
        audit,
        (
            axx,
            ayy,
        ),
    )

    # ========================================================
    # Clean pseudotime bars below a + b only
    # ========================================================

    visual_w = (
        SPATIAL_W
        + GAP
        + UMAP_W
    )

    BAR_AREA_H = 78

    bars = Image.new(
        "RGB",
        (
            visual_w,
            BAR_AREA_H,
        ),
        "white",
    )

    bd = ImageDraw.Draw(bars)

    root_specs = [
        ("R0: C13", (194, 45, 59)),
        ("R1: C00", (37, 99, 190)),
        ("R2: C21", (30, 135, 80)),
    ]

    bar_gap = 30

    bar_w = (
        visual_w
        - 2 * bar_gap
    ) // 3

    bar_y = 27
    bar_h = 13

    root_label_font = load_font(14, True)
    tiny = load_font(11, False)

    def blend(color, amount):

        return tuple(
            int(
                round(
                    channel
                    + (
                        255 - channel
                    )
                    * amount
                )
            )
            for channel in color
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

        for xx in range(bar_w):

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
            (0, 0),
            name,
            font=root_label_font,
        )

        tw = bbox[2] - bbox[0]

        bd.text(
            (
                x0
                + (
                    bar_w
                    - tw
                )
                // 2,
                4,
            ),
            name,
            fill=color,
            font=root_label_font,
        )

        bd.text(
            (
                x0,
                bar_y + 18,
            ),
            "early",
            fill=(80, 80, 80),
            font=tiny,
        )

        bbox = bd.textbbox(
            (0, 0),
            "late",
            font=tiny,
        )

        lw = bbox[2] - bbox[0]

        bd.text(
            (
                x0 + bar_w - lw,
                bar_y + 18,
            ),
            "late",
            fill=(80, 80, 80),
            font=tiny,
        )

    out = Image.new(
        "RGB",
        (
            ROW_W,
            PANEL_H + BAR_AREA_H,
        ),
        "white",
    )

    out.paste(
        row,
        (0, 0),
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

    TITLE_H = 22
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
    relation = build_relation_compact()
    refinement = build_refinement_first_row()

    # --------------------------------------------------------
    # no overall title
    # --------------------------------------------------------

    PAGE_W = 4700
    MARGIN_X = 46
    MARGIN_Y = 36

    OUTER_H = 58

    GAP_A_BC = 34
    GAP_BC_D = 46

    MID_GAP = 36

    content_w = PAGE_W - 2 * MARGIN_X

    # --------------------------------------------------------
    # A
    # --------------------------------------------------------
    candidate = fit(candidate, content_w, 980)

    # --------------------------------------------------------
    # B + C
    # B left, C right
    # --------------------------------------------------------
    b_w = 2100
    c_w = content_w - MID_GAP - b_w

    soft = fit(soft, b_w, 1320)
    relation = fit(relation, c_w, 1320)

    mid_h = max(soft.height, relation.height)

    # --------------------------------------------------------
    # D
    # make it clearly larger
    # --------------------------------------------------------
    refinement = fit(refinement, content_w, 1080)

    PAGE_H = (
        MARGIN_Y
        + OUTER_H + candidate.height
        + GAP_A_BC
        + OUTER_H + mid_h
        + GAP_BC_D
        + OUTER_H + refinement.height
        + MARGIN_Y
    )

    canvas = Image.new("RGB", (PAGE_W, PAGE_H), "white")

    # =========================
    # A
    # =========================
    y_a = MARGIN_Y
    add_outer_header(canvas, MARGIN_X, y_a, "A", "Root-specific candidate trajectories")

    canvas.paste(
        candidate,
        (MARGIN_X + (content_w - candidate.width) // 2, y_a + OUTER_H)
    )

    # =========================
    # B and C
    # =========================
    y_mid = y_a + OUTER_H + candidate.height + GAP_A_BC

    # B
    add_outer_header(canvas, MARGIN_X, y_mid, "B", "Soft root assignment")
    canvas.paste(
        soft,
        (MARGIN_X + (b_w - soft.width) // 2, y_mid + OUTER_H)
    )

    # C
    x_c = MARGIN_X + b_w + MID_GAP
    add_outer_header(canvas, x_c, y_mid, "C", "Cross-trajectory relations")
    canvas.paste(
        relation,
        (x_c + (c_w - relation.width) // 2, y_mid + OUTER_H)
    )

    # =========================
    # D
    # =========================
    y_d = y_mid + OUTER_H + mid_h + GAP_BC_D
    add_outer_header(
        canvas,
        MARGIN_X,
        y_d,
        "D",
        "Representative trajectories before and after tree refinement"
    )

    # D ??????????
    canvas.paste(
        refinement,
        (MARGIN_X + (content_w - refinement.width) // 2, y_d + OUTER_H)
    )

    save_png_pdf(canvas, "Figure2_revised_final_compact")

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