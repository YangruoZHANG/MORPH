#!/usr/bin/env python3
"""Render a PDF into page PNGs with bundled pypdfium2."""

from pathlib import Path
import sys
import pypdfium2 as pdfium


pdf_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
pdf = pdfium.PdfDocument(str(pdf_path))
for index, page in enumerate(pdf):
    image = page.render(scale=1.7).to_pil()
    image.save(out_dir / f"page-{index + 1}.png")
print(len(pdf))
