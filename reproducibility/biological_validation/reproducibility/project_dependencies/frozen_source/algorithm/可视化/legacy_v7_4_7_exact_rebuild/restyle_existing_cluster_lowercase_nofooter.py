from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

# This is a STYLE-ONLY patch.
# It does not reload data, rerun clustering, recompute UMAP, or alter any plotted values.

INPUT = Path(
    r"D:\桌面\NicheForest\outputs\CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
    r"\01_all_datasets_graph_constrained_clusters_auto_k_detailed"
    r"\xenium_breast\stages\02A_current_formal_clusters_three_panel.png"
)

OUTPUT = INPUT.with_name("02A_current_formal_clusters_three_panel_lowercase_nofooter.png")

# Reference geometry of the accepted PNG you showed me.
REF_W = 2048
REF_H = 613

def scaled(v: float, current: int, reference: int) -> int:
    return int(round(v * current / reference))

def main() -> None:
    if not INPUT.is_file():
        raise FileNotFoundError(INPUT)

    im = Image.open(INPUT).convert("RGB")
    draw = ImageDraw.Draw(im)

    # Use the same sans-serif family Matplotlib normally uses.
    font_path = font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Sans", weight="bold"),
        fallback_to_default=True,
    )
    font_size = max(12, scaled(18, im.width, REF_W))
    font = ImageFont.truetype(font_path, size=font_size)

    # Replace only the internal panel letters A/B/C -> a/b/c.
    # The surrounding titles and plots are untouched.
    panels = [
        # x0, y0, x1, y1, letter, text_x, text_y
        (20, 8, 58, 52, "a", 29, 12),
        (730, 8, 770, 52, "b", 740, 12),
        (1358, 0, 1395, 45, "c", 1368, 3),
    ]

    sx = im.width / REF_W
    sy = im.height / REF_H

    for x0, y0, x1, y1, letter, tx, ty in panels:
        box = (
            int(round(x0 * sx)),
            int(round(y0 * sy)),
            int(round(x1 * sx)),
            int(round(y1 * sy)),
        )
        draw.rectangle(box, fill="white")
        draw.text(
            (int(round(tx * sx)), int(round(ty * sy))),
            letter,
            fill="black",
            font=font,
        )

    # Remove only the global explanatory footer sentence.
    # Keep axis labels, ticks, legends, colorbars, titles and all data intact.
    footer_top = int(round(im.height * 0.925))
    draw.rectangle((0, footer_top, im.width, im.height), fill="white")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    im.save(OUTPUT, dpi=(300, 300))

    print("[DONE] style-only cluster figure patch")
    print(f"[INPUT]  {INPUT}")
    print(f"[OUTPUT] {OUTPUT}")

if __name__ == "__main__":
    main()
