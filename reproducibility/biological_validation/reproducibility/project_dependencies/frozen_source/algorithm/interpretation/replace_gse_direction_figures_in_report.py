#!/usr/bin/env python3
"""Replace the GSE overview and C29 images in the final Word report.

The edit is deliberately local: it preserves every OOXML part except the two
embedded image binaries already linked from the document.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

from docx import Document
from PIL import Image


def embedded_jpeg_bytes(source: Path) -> bytes:
    with Image.open(source) as image:
        if image.mode in {"RGBA", "LA"}:
            canvas = Image.new("RGB", image.size, "white")
            canvas.paste(image, mask=image.getchannel("A"))
            image = canvas
        else:
            image = image.convert("RGB")
        if image.width > 2200:
            height = round(image.height * 2200 / image.width)
            image = image.resize((2200, height), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        image.save(
            buffer,
            "JPEG",
            quality=91,
            subsampling=0,
            optimize=True,
        )
        return buffer.getvalue()


def locate_media_member(docx: Path, old_image: Path) -> str:
    old_hash = sha256(old_image.read_bytes()).hexdigest()
    with ZipFile(docx) as archive:
        matches = [
            member
            for member in archive.namelist()
            if member.startswith("word/media/")
            and sha256(archive.read(member)).hexdigest() == old_hash
        ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one embedded match for {old_image.name}, found {matches}"
        )
    return matches[0]


def replace_media(
    target: Path,
    replacements: dict[str, bytes],
    backup_dir: Path,
) -> None:
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / f"{target.stem}_before_gse_yellow_update.docx"
    shutil.copy2(target, backup)

    temporary = target.with_name(f".{target.name}.gse-image-update.tmp")
    with ZipFile(target, "r") as source, ZipFile(
        temporary, "w", compression=ZIP_DEFLATED
    ) as destination:
        for info in source.infolist():
            payload = replacements.get(info.filename, source.read(info.filename))
            destination.writestr(info, payload)

    # Structural validation before the atomic replacement.
    Document(temporary)
    with ZipFile(temporary) as archive:
        for member, expected in replacements.items():
            actual = archive.read(member)
            if sha256(actual).digest() != sha256(expected).digest():
                raise RuntimeError(f"Replacement verification failed for {member}")
    os.replace(temporary, target)
    print(f"[PASS] backup={backup}")
    print(f"[FINAL] REPORT_IMAGE_REPLACEMENT_PASS {target}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--overview-png", type=Path, required=True)
    parser.add_argument("--c29-png", type=Path, required=True)
    parser.add_argument("--embedded-cache", type=Path, required=True)
    parser.add_argument("--backup-dir", type=Path, required=True)
    args = parser.parse_args()

    report = args.report.resolve()
    cache = args.embedded_cache.resolve()
    old_overview = cache / "GSE_exact_anchor_direction_overview.jpg"
    old_c29 = cache / "GSE_D_C29_exact_anchor_direction.jpg"
    overview_member = locate_media_member(report, old_overview)
    c29_member = locate_media_member(report, old_c29)

    new_overview = embedded_jpeg_bytes(args.overview_png.resolve())
    new_c29 = embedded_jpeg_bytes(args.c29_png.resolve())
    replace_media(
        report,
        {
            overview_member: new_overview,
            c29_member: new_c29,
        },
        args.backup_dir.resolve(),
    )

    # Keep the deterministic embedded-image cache synchronized with the DOCX.
    old_overview.write_bytes(new_overview)
    old_c29.write_bytes(new_c29)
    print(f"[PASS] overview_member={overview_member}")
    print(f"[PASS] c29_member={c29_member}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
