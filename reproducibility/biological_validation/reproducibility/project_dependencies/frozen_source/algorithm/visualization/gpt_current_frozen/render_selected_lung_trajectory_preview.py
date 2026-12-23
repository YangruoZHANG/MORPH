#!/usr/bin/env python3
"""Render the selected lung display without refitting the audited embedding."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from audit_and_select_realdata_display_embedding import (
    ROOT_COLORS,
    draw_embedding,
    draw_skeleton,
    draw_spatial,
    load_dataset,
    setup_style,
)


def main() -> None:
    project = Path(__file__).resolve().parents[3]
    output = project / "outputs/NicheForest_paper_final_figures_20260815/Embedding_Audit"
    data = load_dataset(project, "xenium_lung")
    selected = pd.read_csv(output / "xenium_lung_selected_display_embedding.csv")
    selected = selected.set_index("unit_id").reindex(data["adata"].obs_names)
    coords = selected[["display_1", "display_2"]].to_numpy(float)

    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.25), constrained_layout=True)
    draw_spatial(axes[0], data, "a  Spatial pseudotime")
    draw_embedding(axes[1], data, coords, "b  Frozen-T0-aware display pseudotime")
    draw_skeleton(axes[1], data, coords)
    for root_id, color in ROOT_COLORS.items():
        if root_id in set(data["nodes"]["root_id"].astype(str)):
            axes[1].plot([], [], color=color, lw=2, label=root_id)
    axes[1].legend(loc="lower right", ncol=3, title="Frozen T0")
    for suffix, kwargs in {
        ".png": {"dpi": 400},
        ".pdf": {},
        ".svg": {},
    }.items():
        fig.savefig(output / f"xenium_lung_frozen_T0_trajectory_preview{suffix}",
                    bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


if __name__ == "__main__":
    main()
