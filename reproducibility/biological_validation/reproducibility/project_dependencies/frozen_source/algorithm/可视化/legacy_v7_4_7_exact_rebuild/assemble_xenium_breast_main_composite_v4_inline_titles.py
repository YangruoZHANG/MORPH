from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# ============================================================
# Xenium breast manuscript composite — inline outer titles
# - Outer panel A has label only (no extra title)
# - Outer panel B/C have titles placed inline after the label
# - Candidate / soft-assignment source images are cropped slightly at the top
#   to remove the original centered overall titles and avoid duplication.
# ============================================================

CLUSTER_PATH = Path(
    r"D:\桌面\NicheForest\outputs\CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
    r"\01_all_datasets_graph_constrained_clusters_auto_k_detailed"
    r"\xenium_breast\stages\02A_current_formal_clusters_three_panel_lowercase_nofooter.png"
)

CANDIDATE_PATH = Path(
    r"D:\桌面\NicheForest\outputs\CB_figure"
    r"\candidate_graph_publish_style_v15_nicheforest_v15_lowercase_nofooter_fixed"
    r"\xenium_breast\candidate_graph_overview.png"
)

SOFT_ASSIGNMENT_PATH = Path(
    r"D:\桌面\NicheForest\outputs\CB_figure"
    r"\soft_assignment_v3_lowercase"
    r"\xenium_breast\soft_assignment_overview_v3.png"
)

OUT_DIR = Path(
    r"D:\桌面\NicheForest\outputs\CB_figure"
    r"\xenium_breast_main_composite_v4"
)
OUT_STEM = "xenium_breast_main_composite_v4"

# ---------- layout ----------
TARGET_WIDTH = 3200
SIDE_PAD = 72
TOP_PAD = 44
BOTTOM_PAD = 54
PANEL_GAP = 44
BACKGROUND = (255, 255, 255)
DPI = 300
INNER_WIDTH = TARGET_WIDTH - 2 * SIDE_PAD

# Outer heading line settings
LABEL_FONT_SIZE = 38
TITLE_FONT_SIZE = 34
HEADER_GAP_Y = 8
TITLE_X_GAP = 18

# Top crops to remove the large centered titles already baked into some source images.
# A: no crop, B: candidate title crop, C: soft-assignment title crop.
TOP_CROP_CLUSTER = 0
TOP_CROP_CANDIDATE = 0
TOP_CROP_SOFT = 0

PANELS = [
    {
        "label": "A",
        "title": "Xenium breast: graph-constrained metacell states",
        "path": CLUSTER_PATH,
        "crop_top": TOP_CROP_CLUSTER,
    },
    {
        "label": "B",
        "title": "Xenium breast: candidate graph construction",
        "path": CANDIDATE_PATH,
        "crop_top": TOP_CROP_CANDIDATE,
    },
    {
        "label": "C",
        "title": "Xenium breast: absorbing-Markov soft root assignment",
        "path": SOFT_ASSIGNMENT_PATH,
        "crop_top": TOP_CROP_SOFT,
    },
]


def _load_font(size: int, bold: bool = False):
    candidates = []
    if bold:
        candidates += ["arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf"]
    candidates += ["Arial.ttf", "arial.ttf", "DejaVuSans.ttf", "Times New Roman.ttf", "times.ttf"]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def _open_rgb(path: Path) -> Image.Image:
    if not path.is_file():
        raise FileNotFoundError(
            f"\nRequired finalized panel not found:\n{path}\n"
            "Generate the updated cluster/candidate/soft-assignment figures first."
        )
    return Image.open(path).convert("RGB")


def _crop_top(img: Image.Image, crop_px: int) -> Image.Image:
    crop_px = int(max(0, min(crop_px, img.height - 1)))
    if crop_px == 0:
        return img
    return img.crop((0, crop_px, img.width, img.height))


def _resize_to_width(img: Image.Image, width: int) -> Image.Image:
    if img.width == width:
        return img
    ratio = width / img.width
    new_height = int(round(img.height * ratio))
    return img.resize((width, new_height), Image.LANCZOS)


def assemble() -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    panels = []
    for cfg in PANELS:
        img = _open_rgb(cfg["path"])
        img = _crop_top(img, cfg["crop_top"])
        img = _resize_to_width(img, INNER_WIDTH)
        panels.append({**cfg, "image": img})

    label_font = _load_font(LABEL_FONT_SIZE, bold=True)
    title_font = _load_font(TITLE_FONT_SIZE, bold=True)

    # Compute header height from fonts.
    dummy = Image.new("RGB", (10, 10), BACKGROUND)
    d = ImageDraw.Draw(dummy)
    label_bbox = d.textbbox((0, 0), "A", font=label_font)
    title_bbox = d.textbbox((0, 0), "Xenium breast: candidate graph construction", font=title_font)
    header_h = max(label_bbox[3] - label_bbox[1], title_bbox[3] - title_bbox[1]) + HEADER_GAP_Y

    total_height = TOP_PAD + BOTTOM_PAD
    for i, panel in enumerate(panels):
        total_height += header_h + panel["image"].height
        if i < len(panels) - 1:
            total_height += PANEL_GAP

    canvas = Image.new("RGB", (TARGET_WIDTH, total_height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)

    y = TOP_PAD
    for i, panel in enumerate(panels):
        x = SIDE_PAD
        label = panel["label"]
        title = panel["title"]
        img = panel["image"]

        # draw outer label and optional outer inline title
        draw.text((x, y), label, fill=(0, 0, 0), font=label_font)
        if title:
            label_w = d.textbbox((0, 0), label, font=label_font)[2]
            draw.text((x + label_w + TITLE_X_GAP, y), title, fill=(0, 0, 0), font=title_font)

        y_img = y + header_h
        canvas.paste(img, (x, y_img))

        y = y_img + img.height
        if i < len(panels) - 1:
            y += PANEL_GAP

    out_png = OUT_DIR / f"{OUT_STEM}.png"
    out_tiff = OUT_DIR / f"{OUT_STEM}.tiff"
    out_pdf = OUT_DIR / f"{OUT_STEM}.pdf"

    canvas.save(out_png, dpi=(DPI, DPI))
    canvas.save(out_tiff, compression="tiff_lzw", dpi=(DPI, DPI))
    canvas.save(out_pdf, resolution=DPI)

    log_path = OUT_DIR / "RUN_LOG.txt"
    log_path.write_text(
        "\n".join(
            [
                "[OK] Xenium breast manuscript composite assembled (v4 inline titles)",
                f"cluster={CLUSTER_PATH}",
                f"candidate={CANDIDATE_PATH}",
                f"soft_assignment={SOFT_ASSIGNMENT_PATH}",
                f"top_crop_candidate={TOP_CROP_CANDIDATE}",
                f"top_crop_soft={TOP_CROP_SOFT}",
                f"png={out_png}",
                f"tiff={out_tiff}",
                f"pdf={out_pdf}",
                f"canvas={canvas.width}x{canvas.height}",
                f"dpi={DPI}",
            ]
        ) + "\n",
        encoding="utf-8",
    )

    return [out_png, out_tiff, out_pdf, log_path]


if __name__ == "__main__":
    outputs = assemble()
    print("[DONE] assembled Xenium breast manuscript composite v4")
    for p in outputs:
        print(p)
