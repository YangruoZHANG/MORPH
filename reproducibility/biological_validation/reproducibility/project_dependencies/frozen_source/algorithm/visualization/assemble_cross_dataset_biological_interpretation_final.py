from pathlib import Path
from PIL import Image, ImageChops, ImageDraw, ImageFont

ROOT = Path(
    r"D:\桌面\NicheForest\outputs\CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild\06_final_exact_anchor_direction_v3"
)

OUT = Path(
    r"D:\桌面\NicheForest\outputs\CB_figure\paper_main_composites"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

DATA = [
    (
        "A",
        "GSE",
        "Vascular and T-cell state remodeling",
    ),
    (
        "B",
        "GSE193460",
        "Endothelial states and tumor epithelial stress adaptation",
    ),
    (
        "C",
        "GSE245582",
        "Melanoma IFN–sterol–stress adaptation",
    ),
    (
        "D",
        "xenium_lung",
        "Airway-like epithelial repair and remodeling",
    ),
    (
        "E",
        "xenium_melanoma",
        "Stromal activation and myeloid–tumor interface remodeling",
    ),
    (
        "F",
        "xenium_pancreatic",
        "Ductal–immune interfaces and epithelial repair",
    ),
]

DISPLAY_NAMES = {
    "GSE": "GSE",
    "GSE193460": "GSE193460",
    "GSE245582": "GSE245582",
    "xenium_lung": "Xenium lung",
    "xenium_melanoma": "Xenium melanoma",
    "xenium_pancreatic": "Xenium pancreatic",
}

FIG_TITLE = (
    "Cross-dataset biological interpretation "
    "of representative trajectory systems"
)


def font(size, bold=False):

    names = (
        [
            r"C:\Windows\Fonts\arialbd.ttf",
            "DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\arial.ttf",
            "DejaVuSans.ttf",
        ]
    )

    for name in names:
        try:
            return ImageFont.truetype(
                str(name),
                size=size,
            )
        except Exception:
            pass

    return ImageFont.load_default()


F_BIG = font(
    42,
    True,
)

F_PANEL = font(
    30,
    True,
)

F_TEXT = font(
    25,
    True,
)


def trim_outer_white(img, pad=8):

    img = img.convert("RGB")

    bg = Image.new(
        "RGB",
        img.size,
        "white",
    )

    diff = ImageChops.difference(
        img,
        bg,
    )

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

    w = int(
        round(
            img.width * scale
        )
    )

    h = int(
        round(
            img.height * scale
        )
    )

    return img.resize(
        (w, h),
        Image.Resampling.LANCZOS,
    )


PAGE_W = 4200

MARGIN = 70
COL_GAP = 80
ROW_GAP = 90
TITLE_H = 105

usable = (
    PAGE_W
    - 2 * MARGIN
    - COL_GAP
)

TILE_W = usable // 2
HEADER_H = 95
IMAGE_MAX_H = 850

items = []

for letter, dataset, description in DATA:

    src = (
        ROOT
        / dataset
        / f"{dataset}_exact_anchor_direction_overview_clean_v4.png"
    )

    if not src.is_file():
        raise FileNotFoundError(
            f"Missing clean overview:\n{src}"
        )

    img = trim_outer_white(
        Image.open(src)
    )

    img = fit(
        img,
        TILE_W,
        IMAGE_MAX_H,
    )

    items.append(
        (
            letter,
            dataset,
            description,
            img,
        )
    )


tile_h = (
    HEADER_H
    + IMAGE_MAX_H
)

PAGE_H = (
    MARGIN
    + TITLE_H
    + 3 * tile_h
    + 2 * ROW_GAP
    + MARGIN
)

canvas = Image.new(
    "RGB",
    (PAGE_W, PAGE_H),
    "white",
)

draw = ImageDraw.Draw(
    canvas
)


# ============================================================
# Figure title
# ============================================================

box = draw.textbbox(
    (0, 0),
    FIG_TITLE,
    font=F_BIG,
)

title_w = (
    box[2]
    - box[0]
)

draw.text(
    (
        (PAGE_W - title_w) // 2,
        MARGIN,
    ),
    FIG_TITLE,
    fill="black",
    font=F_BIG,
)


# ============================================================
# A-F dataset groups
# ============================================================

start_y = (
    MARGIN
    + TITLE_H
)

for index, (
    letter,
    dataset,
    description,
    img,
) in enumerate(items):

    row = index // 2
    col = index % 2

    x = (
        MARGIN
        + col
        * (
            TILE_W
            + COL_GAP
        )
    )

    y = (
        start_y
        + row
        * (
            tile_h
            + ROW_GAP
        )
    )

    display = DISPLAY_NAMES[
        dataset
    ]

    # Outer manuscript-level label.
    # Inner labels inside each overview are lowercase a/b.
    draw.text(
        (
            x,
            y,
        ),
        letter,
        fill="black",
        font=F_PANEL,
    )

    draw.text(
        (
            x + 50,
            y,
        ),
        f"{display} — {description}",
        fill="black",
        font=F_TEXT,
    )

    ix = (
        x
        + (
            TILE_W
            - img.width
        )
        // 2
    )

    iy = (
        y
        + HEADER_H
        + (
            IMAGE_MAX_H
            - img.height
        )
        // 2
    )

    canvas.paste(
        img,
        (
            ix,
            iy,
        ),
    )


stem = (
    OUT
    / "Figure_cross_dataset_biological_interpretation_final"
)

canvas.save(
    stem.with_suffix(".png"),
    dpi=(300, 300),
)

canvas.save(
    stem.with_suffix(".pdf"),
    "PDF",
    resolution=300,
)

print(
    "[DONE]",
    stem.with_suffix(".png"),
)

print(
    "[DONE]",
    stem.with_suffix(".pdf"),
)
