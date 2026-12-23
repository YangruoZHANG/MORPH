from __future__ import annotations

import json
import shutil
from pathlib import Path

from evaluate_internal_tree_refinements import (
    BASE_METHOD,
    BASE_PRED,
    KIT,
    OUT,
    load_progression_by_dataset,
    load_records,
    transform_pseudotime,
)


FINAL_METHOD = "adaptive_sequential_causal_potential_msf_tree_internal_refined"
FINAL_ROOT = OUT / "final_predictions"
FINAL_METHOD_DIR = FINAL_ROOT / FINAL_METHOD


def main() -> None:
    records = load_records()
    contexts = load_progression_by_dataset(records)
    if FINAL_ROOT.exists():
        shutil.rmtree(FINAL_ROOT)
    FINAL_METHOD_DIR.mkdir(parents=True)

    metadata = {
        "method_name": FINAL_METHOD,
        "method_version": "tree-internal-refined-pt-v1",
        "output_level": "cell",
        "outputs": {"roots": True, "pseudotime": True, "branches": True, "tree_edges": True},
        "root_source": "method_native",
        "root_source_confirmed": True,
        "tree_source": "method_native",
        "_note": (
            "Final tree-internal refinement: roots, branches, and tree_edges are inherited "
            f"from {BASE_METHOD}; pseudotime is replaced by cell-level marker progression "
            "computed from h5ad early_markers and late_markers, orientation-aligned to the "
            "native tree-distance axis without using timecourse truth."
        ),
    }
    (FINAL_METHOD_DIR / "method_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    rows = []
    for src_path, record in records:
        refined = transform_pseudotime(record, contexts[str(record["dataset"])], "pt_progression")
        refined["method"] = FINAL_METHOD
        (FINAL_METHOD_DIR / src_path.name).write_text(json.dumps(refined), encoding="utf-8")
        rows.append(
            {
                "dataset": refined["dataset"],
                "n_cells": len(refined["cell_ids"]),
                "n_roots": len(refined.get("roots", [])),
                "roots": "|".join(str(x) for x in refined.get("roots", [])),
                "n_tree_edges": len(refined.get("tree_edges", [])),
                "branch_source": "native",
                "pseudotime_source": "marker_progression_refined",
            }
        )

    lines = ["dataset,n_cells,n_roots,roots,n_tree_edges,branch_source,pseudotime_source"]
    for row in rows:
        lines.append(
            ",".join(
                [
                    str(row["dataset"]),
                    str(row["n_cells"]),
                    str(row["n_roots"]),
                    str(row["roots"]),
                    str(row["n_tree_edges"]),
                    str(row["branch_source"]),
                    str(row["pseudotime_source"]),
                ]
            )
        )
    (OUT / "final_prediction_summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    provenance = {
        "base_prediction_dir": str(BASE_PRED),
        "dataset_dir": str(KIT / "datasets_multiroot"),
        "final_method": FINAL_METHOD,
        "final_prediction_dir": str(FINAL_METHOD_DIR),
        "refinement": "pt_progression",
    }
    (OUT / "FINAL_RUN_PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"wrote final predictions to {FINAL_METHOD_DIR}")


if __name__ == "__main__":
    main()
