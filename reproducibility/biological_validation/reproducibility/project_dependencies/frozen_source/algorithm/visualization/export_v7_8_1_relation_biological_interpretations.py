#!/usr/bin/env python
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RELATION_ROOT = (
    ROOT
    / "outputs"
    / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
    / "04_tree_tree_interaction_v12"
)
SOURCE = RELATION_ROOT / "ALL7_FROZEN_RELATION_BIOLOGICAL_INTERPRETATION.csv"


def main() -> None:
    with SOURCE.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["dataset"]].append(row)

    for dataset, dataset_rows in sorted(grouped.items()):
        output = (
            RELATION_ROOT
            / dataset
            / "frozen_relation_biological_interpretation_detailed_v12.csv"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(dataset_rows)
        print(f"[PASS] {dataset}: {len(dataset_rows)} interpretation rows")

    print("[FINAL] ALL7_RELATION_BIOLOGICAL_INTERPRETATION_EXPORT_PASS")


if __name__ == "__main__":
    main()
