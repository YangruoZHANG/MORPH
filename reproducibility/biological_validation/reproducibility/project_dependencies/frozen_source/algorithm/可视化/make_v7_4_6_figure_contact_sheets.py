#!/usr/bin/env python3
"""Create Python-only QA contact sheets for the v7.4.6 figure bundle."""

import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    source = Path(args.input_dir)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    images = sorted(
        [p for p in source.rglob("*.png") if "QA_contact_sheets" not in p.parts],
        key=lambda p: (p.parent.name, "overview" not in p.name, p.name),
    )
    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 24)
    for start in range(0, len(images), 4):
        group = images[start:start + 4]
        sheet = Image.new("RGB", (1800, 1300), "#D1D5DB")
        for index, path in enumerate(group):
            with Image.open(path) as image:
                image = image.convert("RGB")
                image.thumbnail((860, 560), Image.Resampling.LANCZOS)
                tile = Image.new("RGB", (900, 650), "white")
                x = (900 - image.width) // 2
                y = 55 + (560 - image.height) // 2
                tile.paste(image, (x, y))
                draw = ImageDraw.Draw(tile)
                label = f"{path.parent.name} / {path.name}"
                draw.text((14, 12), label[:78], fill="#111827", font=font)
                sheet.paste(tile, ((index % 2) * 900, (index // 2) * 650))
        sheet.save(output / f"contact_{start + 1:02d}_{start + len(group):02d}.jpg", quality=90)


if __name__ == "__main__":
    main()
