from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont


# =========================================================
# Config
# =========================================================

DATASET_ORDER = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]

PANEL_TITLES: Dict[str, str] = {
    "GSE": "Vascular and T-cell state remodeling",
    "GSE193460": "Endothelial states and tumor epithelial stress adaptation",
    "GSE245582": "Melanoma IFN–sterol–stress adaptation",
    "xenium_lung": "Airway-like epithelial repair and remodeling",
    "xenium_melanoma": "Stromal activation and myeloid–tumor interface remodeling",
    "xenium_pancreatic": "Ductal–immune interfaces and epithelial repair",
}

FIGURE_TITLE = "Cross-dataset biological interpretation of representative trajectory systems"

# 对这批 exact-anchor 图更稳的裁切参数
# top: 去掉源图最上方 dataset 总标题
# right: 去掉最右边注释
# inner_top: 去掉左右子图自己的小标题
CROP_CFG: Dict[str, Dict[str, float]] = {
    "default": {
        "top": 0.070,
        "right": 0.225,
        "inner_top": 0.065,
        "middle_gap": 0.020,
        "side_trim": 0.010,
        "bottom_trim": 0.000,
    },
    "GSE": {
        "top": 0.072,
        "right": 0.230,
        "inner_top": 0.070,
        "middle_gap": 0.020,
        "side_trim": 0.010,
        "bottom_trim": 0.000,
    },
    "GSE193460": {
        "top": 0.072,
        "right": 0.230,
        "inner_top": 0.070,
        "middle_gap": 0.020,
        "side_trim": 0.010,
        "bottom_trim": 0.000,
    },
    "GSE245582": {
        "top": 0.072,
        "right": 0.230,
        "inner_top": 0.070,
        "middle_gap": 0.020,
        "side_trim": 0.010,
        "bottom_trim": 0.000,
    },
    "xenium_lung": {
        "top": 0.072,
        "right": 0.235,
        "inner_top": 0.070,
        "middle_gap": 0.020,
        "side_trim": 0.010,
        "bottom_trim": 0.000,
    },
    "xenium_melanoma": {
        "top": 0.072,
        "right": 0.235,
        "inner_top": 0.070,
        "middle_gap": 0.020,
        "side_trim": 0.010,
        "bottom_trim": 0.000,
    },
    "xenium_pancreatic": {
        "top": 0.072,
        "right": 0.235,
        "inner_top": 0.070,
        "middle_gap": 0.020,
        "side_trim": 0.010,
        "bottom_trim": 0.000,
    },
}


# =========================================================
# Fonts
# =========================================================

def pick_font(size: int, bold: bool = False):
    candidates = []
    if bold:
        candidates = [
            "arialbd.ttf",
            "Arial Bold.ttf",
            "DejaVuSans-Bold.ttf",
            "LiberationSans-Bold.ttf",
        ]
    else:
        candidates = [
            "arial.ttf",
            "Arial.ttf",
            "DejaVuSans.ttf",
            "LiberationSans-Regular.ttf",
        ]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


FONT_FIG = pick_font(34, bold=True)
FONT_PANEL = pick_font(24, bold=True)
FONT_SUB = pick_font(18, bold=True)
FONT_INNER = pick_font(16, bold=True)


# =========================================================
# Helpers
# =========================================================

def text_size(draw: ImageDraw.ImageDraw, text: str, font):
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> List[str]:
    words = text.split()
    if not words:
        return [""]
    lines = []
    current = words[0]
    for w in words[1:]:
        trial = current + " " + w
        tw, _ = text_size(draw, trial, font)
        if tw <= max_width:
            current = trial
        else:
            lines.append(current)
            current = w
    lines.append(current)
    return lines


def find_best_png(folder: Path) -> Path:
    pngs = sorted(folder.glob("*.png"))
    if not pngs:
        raise FileNotFoundError(f"No PNG found in {folder}")

    def score(p: Path):
        name = p.name.lower()
        hit = 0
        for kw in ["exact", "anchor", "direction", "overview", "final"]:
            if kw in name:
                hit += 1
        return (hit, p.stat().st_size)

    return sorted(pngs, key=score, reverse=True)[0]


def fit_within(img: Image.Image, max_w: int, max_h: int) -> Image.Image:
    w, h = img.size
    scale = min(max_w / w, max_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), Image.LANCZOS)


def get_cfg(ds: str) -> Dict[str, float]:
    base = dict(CROP_CFG["default"])
    base.update(CROP_CFG.get(ds, {}))
    return base


def split_source_figure(img: Image.Image, ds: str) -> Tuple[Image.Image, Image.Image]:
    """
    把一张 exact-anchor 总图，切成：
    - spatial 左半图（去标题）
    - umap 右半图（去标题、去右侧注释）
    """
    cfg = get_cfg(ds)
    w, h = img.size

    # 1) 去掉整图总标题
    left = int(w * cfg["side_trim"])
    top = int(h * cfg["top"])
    right = int(w * (1.0 - cfg["side_trim"]))
    bottom = int(h * (1.0 - cfg["bottom_trim"]))
    core = img.crop((left, top, right, bottom))

    cw, ch = core.size

    # 2) 先去掉最右注释
    core_no_note = core.crop((0, 0, int(cw * (1.0 - cfg["right"])), ch))
    nw, nh = core_no_note.size

    # 3) 左右二分
    gap = int(nw * cfg["middle_gap"])
    mid = nw // 2

    left_panel = core_no_note.crop((0, int(nh * cfg["inner_top"]), mid - gap, nh))
    right_panel = core_no_note.crop((mid + gap, int(nh * cfg["inner_top"]), nw, nh))

    return left_panel, right_panel


# =========================================================
# Build figure
# =========================================================

def build_figure(root: Path, out_dir: Path, dpi: int = 300):
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_panels = []
    for ds in DATASET_ORDER:
        folder = root / ds
        if not folder.exists():
            raise FileNotFoundError(f"Missing dataset folder: {folder}")
        img_path = find_best_png(folder)
        src = Image.open(img_path).convert("RGB")
        spatial, umap = split_source_figure(src, ds)
        dataset_panels.append((ds, spatial, umap, img_path))

    # 页面布局
    page_w = 3000
    outer_margin = 55
    title_h = 85
    col_gap = 55
    row_gap = 58

    cols = 2
    rows = 3

    # 每个 dataset tile 的宽
    usable_w = page_w - 2 * outer_margin - col_gap
    tile_w = usable_w // 2

    # tile 内部布局
    outer_label_h = 32
    outer_title_h = 52
    inner_label_h = 26
    panel_gap = 26
    bottom_pad = 18

    # 每个 tile 内部左右 panel 目标宽
    each_w = (tile_w - panel_gap) // 2

    # 先缩放所有 panel，估计统一高度
    scaled = []
    max_inner_h = 0
    for ds, spatial, umap, img_path in dataset_panels:
        s_fit = fit_within(spatial, each_w, 370)
        u_fit = fit_within(umap, each_w, 370)
        inner_h = max(s_fit.size[1], u_fit.size[1])
        max_inner_h = max(max_inner_h, inner_h)
        scaled.append((ds, s_fit, u_fit, img_path))

    tile_h = outer_label_h + outer_title_h + inner_label_h + max_inner_h + bottom_pad
    page_h = outer_margin + title_h + rows * tile_h + (rows - 1) * row_gap + outer_margin

    canvas = Image.new("RGB", (page_w, page_h), "white")
    draw = ImageDraw.Draw(canvas)

    # 总标题
    tw, th = text_size(draw, FIGURE_TITLE, FONT_FIG)
    draw.text(((page_w - tw) / 2, outer_margin), FIGURE_TITLE, fill="black", font=FONT_FIG)

    letters = "ABCDEF"
    start_y = outer_margin + title_h

    for i, (ds, spatial, umap, img_path) in enumerate(scaled):
        r = i // cols
        c = i % cols

        x0 = outer_margin + c * (tile_w + col_gap)
        y0 = start_y + r * (tile_h + row_gap)

        # 外层序号 + dataset 标题
        label = letters[i]
        panel_title = PANEL_TITLES[ds]

        draw.text((x0, y0), label, fill="black", font=FONT_PANEL)
        lw, _ = text_size(draw, label, FONT_PANEL)
        title_x = x0 + lw + 12

        title_lines = wrap_text(draw, panel_title, FONT_SUB, tile_w - lw - 18)
        yy = y0
        for line in title_lines[:2]:
            draw.text((title_x, yy + 1), line, fill="black", font=FONT_SUB)
            _, lh = text_size(draw, line, FONT_SUB)
            yy += lh + 4

        # 内层 A/B 标题（干净重加）
        sub_y = y0 + outer_label_h + outer_title_h
        left_title = "Spatial pseudotime"
        right_title = "Raw-cell UMAP pseudotime"

        draw.text((x0 + 6, sub_y), "A", fill="black", font=FONT_INNER)
        draw.text((x0 + 28, sub_y), left_title, fill="black", font=FONT_INNER)

        right_block_x = x0 + each_w + panel_gap
        draw.text((right_block_x + 6, sub_y), "B", fill="black", font=FONT_INNER)
        draw.text((right_block_x + 28, sub_y), right_title, fill="black", font=FONT_INNER)

        # 贴图
        img_y = sub_y + inner_label_h

        sx = x0 + (each_w - spatial.size[0]) // 2
        sy = img_y + (max_inner_h - spatial.size[1]) // 2
        canvas.paste(spatial, (sx, sy))

        ux = right_block_x + (each_w - umap.size[0]) // 2
        uy = img_y + (max_inner_h - umap.size[1]) // 2
        canvas.paste(umap, (ux, uy))

    out_png = out_dir / "Figure_cross_dataset_biological_interpretation_exact_anchor_clean_v2.png"
    out_pdf = out_dir / "Figure_cross_dataset_biological_interpretation_exact_anchor_clean_v2.pdf"

    canvas.save(out_png, dpi=(dpi, dpi))
    canvas.save(out_pdf, "PDF", resolution=dpi)

    print(f"[DONE] {out_png}")
    print(f"[DONE] {out_pdf}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Folder that contains GSE / GSE193460 / GSE245582 / xenium_lung / xenium_melanoma / xenium_pancreatic"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300
    )
    args = parser.parse_args()

    build_figure(args.root, args.out_dir, dpi=args.dpi)


if __name__ == "__main__":
    main()