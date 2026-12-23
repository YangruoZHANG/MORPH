#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Assemble the two finalized xenium_breast figures into one manuscript composite.

Outer panels:
A  Connected representative paths before and after frozen A0 MST
B  Exact-anchor constrained directional skeletons in spatial and UMAP spaces

The source figures are not recomputed. This script only:
1) finds/loads the two finalized PNGs,
2) trims only outer white margins,
3) stacks them vertically,
4) adds manuscript-level A/B labels and titles,
5) writes PNG/TIFF/PDF outputs.

All internal lowercase panel labels are preserved unchanged.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from PIL import Image, ImageChops, ImageDraw, ImageFont


TITLE_A = "Connected representative paths before and after frozen A0 MST"
TITLE_B = "Exact-anchor constrained directional skeletons in spatial and UMAP spaces"


def latest_match(root: Path, patterns: list[str]) -> Optional[Path]:
    hits: list[Path] = []
    for pattern in patterns:
        hits.extend(p for p in root.rglob(pattern) if p.is_file())
    if not hits:
        return None
    return max(hits, key=lambda p: p.stat().st_mtime)


def discover_inputs(project_root: Path) -> tuple[Path, Path]:
    outputs = project_root / "outputs"

    # Figure A: current finalized combined before/after tree-refinement figure.
    preferred_a = (
        outputs
        / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
        / "05_tree_refinement_before_after_v6_2"
        / "xenium_breast"
        / "xenium_breast_tree_refinement_before_after_combined_direct_v1.png"
    )

    if preferred_a.is_file():
        fig_a = preferred_a
    else:
        fig_a = latest_match(
            outputs,
            [
                "xenium_breast_tree_refinement_before_after_combined_direct_v1.png",
                "xenium_breast_tree_refinement_before_after_combined*.png",
            ],
        )

    # Figure B: cleaned exact-anchor overview.
    fig_b = latest_match(
        outputs,
        [
            "xenium_breast_exact_anchor_direction_overview_v3.png",
            "xenium_breast_exact_anchor_direction_overview_v3*.png",
        ],
    )

    if fig_a is None:
        raise FileNotFoundError(
            "Could not locate the finalized tree-refinement combined figure under "
            f"{outputs}"
        )
    if fig_b is None:
        raise FileNotFoundError(
            "Could not locate xenium_breast_exact_anchor_direction_overview_v3.png "
            f"under {outputs}"
        )

    return fig_a, fig_b


def trim_outer_white(
    image: Image.Image,
    threshold: int = 250,
    pad: int = 12,
) -> Image.Image:
    """
    Trim only the outer near-white margin.
    Internal whitespace between panels is intentionally preserved.
    """
    rgb = image.convert("RGB")
    bg = Image.new("RGB", rgb.size, (255, 255, 255))
    diff = ImageChops.difference(rgb, bg).convert("L")

    # Pixels with only tiny deviation from white are treated as background.
    mask = diff.point(lambda x: 255 if x > (255 - threshold) else 0)
    bbox = mask.getbbox()

    # Fallback using a stricter direct grayscale test if needed.
    if bbox is None:
        gray = rgb.convert("L")
        mask = gray.point(lambda x: 0 if x >= threshold else 255)
        bbox = mask.getbbox()

    if bbox is None:
        return rgb

    left, top, right, bottom = bbox
    left = max(0, left - pad)
    top = max(0, top - pad)
    right = min(rgb.width, right + pad)
    bottom = min(rgb.height, bottom + pad)

    return rgb.crop((left, top, right, bottom))


def fit_to_width(image: Image.Image, width: int) -> Image.Image:
    if image.width == width:
        return image
    height = round(image.height * width / image.width)
    return image.resize((width, height), Image.Resampling.LANCZOS)


def load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path(r"C:\Windows\Fonts\Arial.ttf"),
        Path(r"C:\Windows\Fonts\calibrib.ttf"),
    ]

    for path in candidates:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                pass

    for name in ["arialbd.ttf", "DejaVuSans-Bold.ttf"]:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            pass

    return ImageFont.load_default()


def assemble(
    fig_a_path: Path,
    fig_b_path: Path,
    output_png: Path,
    title_a: str = TITLE_A,
    title_b: str = TITLE_B,
    dpi: int = 300,
) -> None:
    a = trim_outer_white(Image.open(fig_a_path).convert("RGB"), pad=10)
    b = trim_outer_white(Image.open(fig_b_path).convert("RGB"), pad=10)

    # Do not upscale unnecessarily. Use the narrower source width as the
    # common manuscript width so no panel is enlarged beyond native detail.
    common_width = min(a.width, b.width)
    a = fit_to_width(a, common_width)
    b = fit_to_width(b, common_width)

    left = 26
    right = 26
    top = 24
    bottom = 28

    title_font = load_bold_font(max(26, round(common_width * 0.016)))
    title_gap = max(10, round(common_width * 0.006))
    group_gap = max(36, round(common_width * 0.022))

    dummy = Image.new("RGB", (10, 10), "white")
    d = ImageDraw.Draw(dummy)
    title_bbox = d.textbbox((0, 0), "Ag", font=title_font)
    title_h = title_bbox[3] - title_bbox[1]

    canvas_w = left + common_width + right
    canvas_h = (
        top
        + title_h + title_gap + a.height
        + group_gap
        + title_h + title_gap + b.height
        + bottom
    )

    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)

    y = top

    # Outer panel A
    draw.text(
        (left, y),
        f"A  {title_a}",
        font=title_font,
        fill="black",
    )
    y += title_h + title_gap
    canvas.paste(a, (left, y))
    y += a.height + group_gap

    # Outer panel B
    draw.text(
        (left, y),
        f"B  {title_b}",
        font=title_font,
        fill="black",
    )
    y += title_h + title_gap
    canvas.paste(b, (left, y))

    output_png.parent.mkdir(parents=True, exist_ok=True)

    output_tiff = output_png.with_suffix(".tiff")
    output_pdf = output_png.with_suffix(".pdf")

    canvas.save(output_png, dpi=(dpi, dpi))
    canvas.save(
        output_tiff,
        dpi=(dpi, dpi),
        compression="tiff_lzw",
    )
    canvas.save(
        output_pdf,
        resolution=float(dpi),
    )

    print("[INPUT A]", fig_a_path)
    print("[INPUT B]", fig_b_path)
    print("[OUTPUT PNG]", output_png)
    print("[OUTPUT TIFF]", output_tiff)
    print("[OUTPUT PDF]", output_pdf)
    print("[SIZE]", canvas.size)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Assemble xenium_breast tree-refinement + exact-anchor figures."
    )
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--figure-a", type=Path, default=None)
    parser.add_argument("--figure-b", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--title-a", default=TITLE_A)
    parser.add_argument("--title-b", default=TITLE_B)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project = args.project_root.resolve()

    auto_a, auto_b = discover_inputs(project)

    fig_a = args.figure_a if args.figure_a is not None else auto_a
    fig_b = args.figure_b if args.figure_b is not None else auto_b

    if not fig_a.is_absolute():
        fig_a = project / fig_a
    if not fig_b.is_absolute():
        fig_b = project / fig_b

    if not fig_a.is_file():
        raise FileNotFoundError(f"Figure A not found: {fig_a}")
    if not fig_b.is_file():
        raise FileNotFoundError(f"Figure B not found: {fig_b}")

    if args.out is None:
        output_png = (
            project
            / "outputs"
            / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
            / "05_tree_refinement_before_after_v6_2"
            / "xenium_breast"
            / "xenium_breast_tree_refinement_direction_composite_AB.png"
        )
    else:
        output_png = args.out
        if not output_png.is_absolute():
            output_png = project / output_png

    assemble(
        fig_a_path=fig_a,
        fig_b_path=fig_b,
        output_png=output_png,
        title_a=args.title_a,
        title_b=args.title_b,
        dpi=args.dpi,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
