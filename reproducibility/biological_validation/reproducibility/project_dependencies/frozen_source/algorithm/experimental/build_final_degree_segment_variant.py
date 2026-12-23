from __future__ import annotations

import json
import shutil
from pathlib import Path

from evaluate_internal_tree_refinements import ForestIndex


OUT = Path(r"D:\桌面\NicheForest\outputs\unified_tree_internal_refinement")
BASE_FINAL_METHOD = "adaptive_sequential_causal_potential_msf_tree_internal_refined"
BASE_FINAL = OUT / "final_predictions" / BASE_FINAL_METHOD
METHOD = f"{BASE_FINAL_METHOD}_degree_segment_branch"
PRED_OUT = OUT / "degree_segment_final_candidate"
METHOD_DIR = PRED_OUT / METHOD


def transform(record: dict) -> dict:
    roots = [str(x) for x in record.get("roots", [])]
    edges = [[str(a), str(b)] for a, b in record.get("tree_edges", [])]
    idx = ForestIndex(roots, edges)
    new_branch = [idx.segment_anchor(str(x)) for x in record["branch"]]
    anchors = set(new_branch) | set(roots)
    new_edges = idx.compressed_edges(anchors)
    out = dict(record)
    out["method"] = METHOD
    out["branch"] = [str(x) for x in new_branch]
    out["tree_edges"] = new_edges
    return out


def main() -> None:
    if PRED_OUT.exists():
        shutil.rmtree(PRED_OUT)
    METHOD_DIR.mkdir(parents=True)
    metadata = {
        "method_name": METHOD,
        "method_version": "final-pt-degree-segment-branch-v1",
        "output_level": "cell",
        "outputs": {"roots": True, "pseudotime": True, "branches": True, "tree_edges": True},
        "root_source": "method_native",
        "root_source_confirmed": True,
        "tree_source": "method_native",
        "_note": "Final refined pseudotime plus degree-2 chain collapsed branch labels for direction-oriented diagnostic.",
    }
    (METHOD_DIR / "method_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    n = 0
    for path in sorted(BASE_FINAL.glob("*.json")):
        if path.name == "method_metadata.json":
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        (METHOD_DIR / path.name).write_text(json.dumps(transform(record)), encoding="utf-8")
        n += 1
    print(f"wrote {n} predictions to {METHOD_DIR}")


if __name__ == "__main__":
    main()
