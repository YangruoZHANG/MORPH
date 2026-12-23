#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont


FIG1_TITLE = "Overview of graph-constrained metacell states and candidate trajectories"
FIG2_TITLE = "Root assignment and cross-trajectory relations"

FIG1_A = "Graph-constrained metacell states"
FIG1_B = "Candidate trajectories"

FIG2_A = "Soft root assignment"
FIG2_B = "Cross-trajectory relations"


def load_font(size: int, bold: bool = True):
    candidates = []
    if bold:
        candidates += [
            Path(r"C:\Windows\Fonts\arialbd.ttf"),
            Path(r"C:\Windows\Fonts\calibrib.ttf"),
        ]
    else:
        candidates += [
            Path(r"C:\Windows\Fonts\arial.ttf"),
            Path(r"C:\Windows\Fonts\calibri.ttf"),
        ]

    for p in candidates:
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                pass

    for name in (["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            pass

    return ImageFont.load_default()


def trim_outer_white(img: Image.Image, threshold: int = 248, pad: int = 8) -> Image.Image:
    """
    Remove only the outer near-white margin.
    Internal whitespace and panel geometry are preserved.
    """
    img = img.convert("RGB")
    bg = Image.new("RGB", img.size, (255, 255, 255))
    diff = ImageChops.difference(img, bg).convert("L")
    mask = diff.point(lambda x: 255 if x > (255 - threshold) else 0)
    bbox = mask.getbbox()

    if bbox is None:
        gray = img.convert("L")
        mask = gray.point(lambda x: 0 if x >= threshold else 255)
        bbox = mask.getbbox()

    if bbox is None:
        return img

    l, t, r, b = bbox
    return img.crop((
        max(0, l - pad),
        max(0, t - pad),
        min(img.width, r + pad),
        min(img.height, b + pad),
    ))


def resize_to_width(img: Image.Image, width: int) -> Image.Image:
    if img.width == width:
        return img
    h = int(round(img.height * width / img.width))
    return img.resize((width, h), Image.Resampling.LANCZOS)


def make_group(
    title: str,
    a_path: Path,
    a_title: str,
    b_path: Path,
    b_title: str,
    output_png: Path,
    dpi: int = 300,
):
    for p in (a_path, b_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing input figure: {p}")

    a = trim_outer_white(Image.open(a_path).convert("RGB"))
    b = trim_outer_white(Image.open(b_path).convert("RGB"))

    # Use a common width without enlarging either source unnecessarily.
    common_w = min(a.width, b.width)
    a = resize_to_width(a, common_w)
    b = resize_to_width(b, common_w)

    side = max(28, round(common_w * 0.015))
    top = max(24, round(common_w * 0.012))
    bottom = max(28, round(common_w * 0.015))
    group_gap = max(34, round(common_w * 0.020))
    title_gap = max(12, round(common_w * 0.006))

    overall_font = load_font(max(30, round(common_w * 0.019)), bold=True)
    panel_font = load_font(max(26, round(common_w * 0.016)), bold=True)

    dummy = Image.new("RGB", (20, 20), "white")
    dd = ImageDraw.Draw(dummy)

    overall_bbox = dd.textbbox((0, 0), "Ag", font=overall_font)
    overall_h = overall_bbox[3] - overall_bbox[1]

    panel_bbox = dd.textbbox((0, 0), "Ag", font=panel_font)
    panel_h = panel_bbox[3] - panel_bbox[1]

    canvas_w = common_w + side * 2
    canvas_h = (
        top
        + overall_h + title_gap
        + panel_h + title_gap + a.height
        + group_gap
        + panel_h + title_gap + b.height
        + bottom
    )

    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)

    y = top

    # Figure-level title
    draw.text((side, y), title, font=overall_font, fill="black")
    y += overall_h + title_gap

    # Outer panel A
    draw.text((side, y), f"A  {a_title}", font=panel_font, fill="black")
    y += panel_h + title_gap
    canvas.paste(a, (side, y))
    y += a.height + group_gap

    # Outer panel B
    draw.text((side, y), f"B  {b_title}", font=panel_font, fill="black")
    y += panel_h + title_gap
    canvas.paste(b, (side, y))

    output_png.parent.mkdir(parents=True, exist_ok=True)

    # PNG is the primary output and must not be blocked by
    # optional TIFF/PDF encoding failures.
    canvas.save(output_png, dpi=(dpi, dpi))
    print(f"[DONE] {output_png}")

    # PDF: optional
    try:
        pdf_path = output_png.with_suffix(".pdf")
        canvas.save(
            pdf_path,
            resolution=float(dpi),
        )
        print(f"[DONE] {pdf_path}")
    except Exception as exc:
        print(f"[WARN] PDF export failed: {type(exc).__name__}: {exc}")

    # TIFF export intentionally disabled in this assembler.
    # Generate PNG/PDF first; convert TIFF separately if required.


def main():
    ap = argparse.ArgumentParser(
        description="Assemble Figure 1 and Figure 2 for xenium_breast manuscript."
    )

    ap.add_argument("--cluster", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--soft", type=Path, required=True)
    ap.add_argument("--relation", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dpi", type=int, default=300)

    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    make_group(
        title=FIG1_TITLE,
        a_path=args.cluster,
        a_title=FIG1_A,
        b_path=args.candidate,
        b_title=FIG1_B,
        output_png=args.out_dir / "Figure1_metacell_states_and_candidate_trajectories.png",
        dpi=args.dpi,
    )

    make_group(
        title=FIG2_TITLE,
        a_path=args.soft,
        a_title=FIG2_A,
        b_path=args.relation,
        b_title=FIG2_B,
        output_png=args.out_dir / "Figure2_root_assignment_and_cross_trajectory_relations.png",
        dpi=args.dpi,
    )

    print("")
    print("[NOTE] Figure 3 is not regenerated by this script.")


if __name__ == "__main__":
    main()
