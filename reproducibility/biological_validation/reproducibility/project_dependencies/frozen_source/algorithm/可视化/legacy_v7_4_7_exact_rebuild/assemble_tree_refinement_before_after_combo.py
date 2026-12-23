#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

from PIL import Image
import matplotlib.pyplot as plt


def crop_rel(img: Image.Image, box: Tuple[float, float, float, float]) -> Image.Image:
    w, h = img.size
    x0, y0, x1, y1 = box
    return img.crop((int(round(x0 * w)), int(round(y0 * h)),
                     int(round(x1 * w)), int(round(y1 * h))))


def extract_rootwise(rootwise_path: Path) -> List[Image.Image]:
    """
    从 root-wise 长图里抽取 12 个 panel：
    R0/R1/R2 × (UMAP before, UMAP after, spatial before, spatial after)
    """
    img = Image.open(rootwise_path).convert("RGB")

    # 两列：before / after（去掉 change）
    col_boxes = [
        (0.145, 0.0, 0.396, 0.0),  # before
        (0.419, 0.0, 0.669, 0.0),  # after
    ]

    # 六行：R0 UMAP / R0 spatial / R1 UMAP / R1 spatial / R2 UMAP / R2 spatial
    # 这里已经尽量裁掉原来的小标题，只保留内容区与坐标轴
    row_boxes = [
        (0.122, 0.229),  # R0 UMAP
        (0.255, 0.367),  # R0 spatial
        (0.393, 0.501),  # R1 UMAP
        (0.529, 0.643),  # R1 spatial
        (0.671, 0.777),  # R2 UMAP
        (0.807, 0.919),  # R2 spatial
    ]

    out = []
    for y0, y1 in row_boxes:
        for x0, _, x1, _ in col_boxes:
            out.append(crop_rel(img, (x0, y0, x1, y1)))
    return out


def extract_overview(overview_path: Path) -> List[Image.Image]:
    """
    从 overview 宽图里抽取 4 个 panel：
    A/B/E/F，即 UMAP before, UMAP after, spatial before, spatial after
    """
    img = Image.open(overview_path).convert("RGB")

    boxes = [
        (0.102, 0.172, 0.331, 0.455),  # A UMAP before
        (0.368, 0.172, 0.596, 0.455),  # B UMAP after
        (0.112, 0.623, 0.315, 0.845),  # E spatial before
        (0.379, 0.623, 0.582, 0.845),  # F spatial after
    ]
    return [crop_rel(img, b) for b in boxes]


def add_panel(ax, img: Image.Image, letter: str, title: str):
    ax.imshow(img)
    ax.axis("off")

    # 新的 panel 序号：小写 a, b, c...
    ax.text(
        0.0, 1.035, letter,
        transform=ax.transAxes,
        ha="left", va="bottom",
        fontsize=12.5, fontweight="bold"
    )

    # 新标题
    ax.text(
        0.055, 1.035, title,
        transform=ax.transAxes,
        ha="left", va="bottom",
        fontsize=11.2, fontweight="semibold"
    )


def build(out_path: Path,
          overview_imgs: List[Image.Image],
          root_imgs: List[Image.Image],
          dpi: int):
    titles = [
        "Overview UMAP · Before",
        "Overview UMAP · After",
        "Overview spatial · Before",
        "Overview spatial · After",

        "R0 (C13) · UMAP · Before",
        "R0 (C13) · UMAP · After",
        "R0 (C13) · spatial · Before",
        "R0 (C13) · spatial · After",

        "R1 (C00) · UMAP · Before",
        "R1 (C00) · UMAP · After",
        "R1 (C00) · spatial · Before",
        "R1 (C00) · spatial · After",

        "R2 (C21) · UMAP · Before",
        "R2 (C21) · UMAP · After",
        "R2 (C21) · spatial · Before",
        "R2 (C21) · spatial · After",
    ]

    letters = list("abcdefghijklmnop")
    panels = overview_imgs + root_imgs

    fig = plt.figure(figsize=(16, 17.2), facecolor="white")
    gs = fig.add_gridspec(
        4, 4,
        left=0.035, right=0.99, top=0.985, bottom=0.02,
        wspace=0.08, hspace=0.18
    )

    for i, panel in enumerate(panels):
        r, c = divmod(i, 4)
        ax = fig.add_subplot(gs[r, c])
        add_panel(ax, panel, letters[i], titles[i])

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rootwise-image", required=True,
                    help="root-wise 长图路径")
    ap.add_argument("--overview-image", required=True,
                    help="overview 宽图路径")
    ap.add_argument("--out", required=True,
                    help="输出 PNG 路径")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    rootwise = Path(args.rootwise_image)
    overview = Path(args.overview_image)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if not rootwise.is_file():
        raise FileNotFoundError(f"Missing root-wise image: {rootwise}")
    if not overview.is_file():
        raise FileNotFoundError(f"Missing overview image: {overview}")

    root_imgs = extract_rootwise(rootwise)
    overview_imgs = extract_overview(overview)
    build(out, overview_imgs, root_imgs, args.dpi)

    print(f"[OK] saved: {out}")
    print(f"[OK] saved: {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()